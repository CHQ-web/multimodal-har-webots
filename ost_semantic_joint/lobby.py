"""Predict L8 and L11-D for the lobby from its verified L5 parents. No labels."""
import argparse
from collections import Counter
from pathlib import Path
import csv,json
import numpy as np
from real_data import checksum,table,write_json
from semantic2d_calibration import transform_to_root
from geometry import Geometry,project,HEIGHT,timings
from splitter import leg_metrics
from temporal import History,accumulate,select
from model import Background,decide
from uncertainty import LegHistory,guide,persistence_at_points


def associate(row,p,filled,bg,history,g,shift,dt):
    j,a,b,k=(int(row[t]) for t in ('scan','start_beam','end_beam','beam'))
    if not (j>=0 and (a+b)//2==k and bg.valid[j,a:b+1].all() and
            np.isclose(float(row['range_m']),bg.raw[j,k])):
        raise ValueError('Invalid parent')
    beams=np.arange(a,b+1)
    points=bg.xy(j,beams)
    spot=np.array([[float(row[t]) for t in ('u','v')]])
    floor=np.array([[float(row[t]) for t in ('floor_u','floor_v')]])
    pairs=leg_metrics(spot,floor,p)
    row['side']=''
    if pairs:
        knee,ds,da,_=min(pairs,key=lambda pair:pair[1][0])
        row.update(side='left' if knee==13 else 'right',shank_px=ds[0],floor_ankle_px=da[0])
    gate=decide(row,p,float(np.linalg.norm(points[0]-points[-1])),*bg.votes(j,points))
    out=dict(L8=gate['L8'],weight=gate['weight'])
    # Same D branch as the frozen two-floor evaluator. Avoid computing A/B/C here.
    pack=history.collect(j,beams,True)
    xy=pack[0].reshape(-1,2)
    xyz=np.column_stack([xy,np.zeros(len(xy))])
    uv=project(xyz,*g.params)+[0,shift]
    foot=project(xyz-[0,0,HEIGHT],*g.params)+[0,shift]
    x,y,X,Y=p['box']
    inside=((uv>=[x,y])&(uv<=[X,Y])).all(axis=1)
    guidance=guide(leg_metrics(uv,foot,filled),filled,inside,'L11-D').reshape(-1,10)
    count,support,_=accumulate(*pack,10,guidance)
    age=(int(row['rgb_ns'])-int(bg.st[j])-np.rint(beams*dt*1e9))/1e6
    prior=.30*float(row['L5_score'])+.15*min(1.,float(row['margin'])/.35)
    static=.5*(gate['persistence']+persistence_at_points(bg,j,points))
    score=prior+.10*(1-static)-.25*static+.30*np.maximum(0,guidance[:,0])+.15*support
    action,idx=select(points,guidance[:,0],(age>=0)&(age<=50),count,10,score)
    out['L11-D']=action
    if idx is not None:
        out.update({'L11-D_beam':int(beams[idx]),'L11-D_weight':float(score[idx])})
    return out


def replay(cfg,dest):
    files={k:Path(v['path']) for k,v in cfg['files'].items()}
    for k,v in cfg['files'].items():
        if checksum(files[k])!=v['sha']:
            raise ValueError('Input drift '+k)
    meta=json.loads(files['sensors'].read_text(encoding='utf8'))
    g=Geometry(json.loads(files['model'].read_text(encoding='utf8')))
    s=meta['scan']
    dt=s['time_increment']
    tf,path=transform_to_root(meta['tf_static'],s['frame'])
    if (path[-1]!='base_link' or meta['sequence']!=cfg['sequence'] or
            meta['hashes']['scans.npz']!=cfg['files']['scans']['sha']):
        raise ValueError('Wrong sensors')
    with np.load(files['scans']) as z, np.load(files['odom']) as od:
        bg=Background(z['raw'],z['valid'],z['stamp_ns'],z['arrival_ns'],g.cs,tf,od['times'],od['values'])
    hist=History(bg)
    memory=LegHistory()
    output=[]
    keys=('frame','track_id','rgb_ns','scan')
    def rows(k):
        with files[k].open(encoding='utf-8-sig') as f:
            yield from csv.DictReader(f)
    matched,dec=rows('matches'),rows('prior')
    with files['pose'].open(encoding='utf8') as f:
        for i,frame in enumerate(map(json.loads,f)):
            t,j=frame['rgb_ns'],frame['scan_index']
            for p in frame['tracks']:
                r,d=next(matched),next(dec)
                if (i!=frame['frame'] or any(tuple(int(u[k]) for k in keys)!=(i,p['track_id'],t,j)
                        for u in (r,d)) or not np.allclose(p['box'],[float(r['box_'+k]) for k in ('x1','y1','x2','y2')])):
                    raise ValueError('Clock or box drift')
                filled,_=memory.update(p,t)
                item={k:d[k] for k in (*keys,'L5','beam')}
                item.update({'L8':'prior_reject','weight':0.,'L11-D':'prior_reject','L11-D_beam':'','L11-D_weight':0.})
                if d['L5']=='accept':
                    if not (d['beam']==r['beam'] and j>=0 and bg.sa[j]<=frame['arrival_ns']
                            and bg.st[j]+round(1080*dt*1e9)<=t):
                        raise ValueError('Parent mismatch')
                    r['L5_score']=d['L5_score']
                    item.update(associate(r,p,filled,bg,hist,g,cfg['shift'],dt))
                output.append(item)
    if (i+1!=cfg['frames'] or len(output)!=cfg['rows'] or
            any(next(it,None) is not None for it in (matched,dec))):
        raise ValueError('Incomplete replay')
    table(dest/'decisions.csv',output,list(output[0]))
    return dict(rows=len(output),sequence=cfg['sequence'],L8=Counter(r['L8'] for r in output),
                L11D=Counter(r['L11-D'] for r in output),development_only=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['full'],required=True)
    parser.add_argument('--split',choices=['validation'],required=True)
    parser.parse_args()
    root=Path.cwd().parent
    dst=root/('pass2' if (root/'pass1').exists() else 'pass1')
    dst.mkdir()
    summary=replay(json.loads(Path('config.json').read_text(encoding='utf8')),dst)
    summary['products']={f.name:checksum(f) for f in sorted(dst.iterdir())}
    write_json(dst/'summary.json',summary)
    print(json.dumps(summary,allow_nan=False))
