"""Audit the frozen SERC candidate set. Never assign an adjacent scan's labels to a raw scan."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,csv,json
import numpy as np
from real_data import checksum,table,write_json
from geometry import Geometry,HEIGHT,project
from semantic2d_calibration import pair_scans,inside
from screen import measurements,match
from model import grids,LIMIT

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def observe(j,g,raw,labels,delta):
    b=np.flatnonzero((raw[j]>=.5)&(raw[j]<=12)&np.isfinite(raw[j]))
    xyz=np.c_[g.cs[b]*raw[j,b,None],np.zeros(len(b))]
    uv=project(xyz,*g.params)+delta
    foot=project(xyz-[0,0,HEIGHT],*g.params)+delta
    ok=inside(uv,640,360)&np.isfinite(foot).all(1)
    return np.c_[labels[j,b],b,raw[j,b],uv,foot][ok]

def check(points,people,row):
    match(list(people.values()),points)
    p=people[row]
    ids=set(map(int,p['beams'].split()))
    hits=points[[int(k) in ids for k in points[:,1]]] if len(points) else points
    adjacent=(np.diff(hits[:,1])==1)&(abs(np.diff(hits[:,2]))<=.14)
    partner=np.flatnonzero(adjacent)
    pair_ids=np.unique(np.r_[partner,partner+1])
    cls=hits[pair_ids,0].astype(int)
    person=any(hits[i,0]==hits[i+1,0]==4 for i in partner)
    assert p['echo']==int(bool(len(partner)))
    return dict(hits=len(hits),pair=int(p['echo']),person=int(person),
                classes=' '.join(map(str,sorted(set(cls)))),beams=p['beams'],
                min_range=round(float(hits[:,2].min()),3) if len(hits) else '',
                max_range=round(float(hits[:,2].max()),3) if len(hits) else '')

def run(cfg,out):
    paths={k:Path(s['path']) for k,s in cfg['files'].items()}
    for k,file in paths.items():
        if checksum(file)!=cfg['files'][k]['sha']: raise ValueError(k)
    with paths['poses_csv'].open(encoding='utf-8-sig') as fp:
        src=sorted((p for p in csv.DictReader(fp) if p['clear']==p['sitting']=='1'),key=lambda p:int(p['row']))
    if len(src)!=86 or len({p['row'] for p in src})!=86: raise ValueError('candidate set')
    m=read(paths['meta'])
    if m['code']!='SE' or m['sequence']!='2025-07-08-13-32-08': raise ValueError('scene')
    g=Geometry(read(paths['cal']))
    shift=read(paths['coverage'])['shift']
    poses=np.load(paths['poses'])
    with np.load(paths['data']) as z:
        t,arrival=z['images'].T[:2]
        st,sa=z['scan_t'].T
        raw,labels,idx=z['raw'],z['labels'],z['index']
    duration=round(m['scan']['time_increment']*1080*1e9)
    j0=pair_scans(t,arrival,st,sa,duration)
    known=np.flatnonzero(idx>=0)
    mid=st+duration//2
    records=[]
    by_track=defaultdict(list)
    clips=[]
    cases=[]
    sensitivity=[]
    continuity=[]
    offsets=[(0,0),(-6,0),(6,0),(0,-6),(0,6)]
    for p in src:
        f,i,j,track=map(int,[p['frame'],p['row'],p['scan'],p['track']])
        if j0[f]!=j or j<0 or idx[j]!=int(p['reference']) or t[f]!=int(p['ns']): raise ValueError('source join')
        people={k:measurements(poses[k]) for k in np.flatnonzero(poses[:,0]==f)}
        people={k:v for k,v in people.items() if v}
        h=known[np.argmin(abs(mid[known]-t[f]))]
        if abs(mid[h]-t[f])>25_000_000: h=-1
        r=dict(frame=f,track=track,row=i,ns=int(t[f]),scan=j,source=int(idx[j]),original=p['reason'],
               visible=int(p['visible']),min_leg=float(p['min_leg']),age_ms=float(p['age_ms']))
        card=dict(pose=np.c_[poses[i,1:35].reshape(17,2),poses[i,35:]].round(3).tolist())
        for mode,k in [('primary',j),('offline',h)]:
            if k<0: continue
            points=observe(k,g,raw,labels,[0,shift])
            v=check(points,people,i)
            if not people[i]['clear'] or not people[i]['sitting']: raise ValueError('pose mismatch')
            if mode=='primary':
                if v['person']!=int(p['strict']): raise ValueError('reference mismatch')
                r.update(v)
                r['outcome']=('no_pair' if not v['pair'] else 'unknown_pair' if idx[j]<0 else
                              'person_pair' if v['person'] else 'nonperson_pair')
            else:
                r.update(offline_scan=int(k),offline_dt_ms=round((mid[k]-t[f])/1e6,3),
                         offline_pair=v['pair'],offline_person=v['person'],offline_classes=v['classes'])
                if r['outcome']=='unknown_pair':
                    # Only compare the same angular bins, without transferring any class.
                    primary=np.array(list(map(int,r['beams'].split())),dtype=int)
                    common=np.intersect1d(primary,np.array(list(map(int,v['beams'].split())),dtype=int))
                    for cm in [5,10,15]:
                        ids=common[abs(raw[j,common]-raw[k,common])<=cm/100]
                        pairs=(np.diff(ids)==1)&(abs(np.diff(raw[j,ids]))<=.14)&(abs(np.diff(raw[k,ids]))<=.14)
                        classes=labels[k,ids]
                        isperson=pairs&(classes[:-1]==4)&(classes[1:]==4)
                        continuity.append(dict(frame=f,track=track,row=i,scan=j,offline_scan=int(k),tol_cm=cm,
                            original_bins=len(primary),common_bins=len(common),stable_bins=len(ids),
                            stable_pair=int(pairs.any()),neighbor_person_pair=int(isperson.any()),
                            stable_indices=' '.join(map(str,ids)),neighbor_labels=' '.join(map(str,classes))))
            x,y,X,Y=people[i]['box']
            around=points[(points[:,3]>=x-25)&(points[:,3]<=X+25)&(points[:,4]>=y-25)&(points[:,4]<=Y+25)]
            hits=set(map(int,v['beams'].split()))
            card[mode]=[[int(b),round(float(rng),3),round(u,2),round(vv,2),int(c),int(b in hits)]
                        for c,b,rng,u,vv,_,_ in around]
        for dx,dy in offsets:
            beams=observe(j,g,raw,labels,[dx,shift+dy])
            v=check(beams,people,i)
            sensitivity.append(dict(frame=f,track=track,row=i,dx=dx,dy=dy,known=int(idx[j]>=0),
                                    raw_pair=v['pair'],person_pair=v['person']))
        cases.append(dict(card,**r))
        records.append(r)
        by_track[track].append(r)
    fields=list(dict.fromkeys(k for r in records for k in r))
    table(out/'candidates.csv',records,fields)
    table(out/'sensitivity.csv',sensitivity,list(sensitivity[0]))
    table(out/'continuity.csv',continuity,list(continuity[0]))
    write_json(out/'overlay.json',cases)
    for track,seq in by_track.items():
        # Only consecutive original frames, no bridging a missing skeleton or prior episode.
        parts=np.split(np.arange(len(seq)),np.where(np.diff([r['frame'] for r in seq])!=1)[0]+1)
        for part in parts:
            block=[seq[i] for i in part]
            ts=np.array([x['ns'] for x in block])
            for clock,ix,age in grids(ts):
                if age.max()>LIMIT or len(set(ix))<14: continue
                selected=[block[i] for i in ix]
                clips.append(dict(track=track,first=selected[0]['frame'],last=selected[-1]['frame'],
                    distinct=len(set(ix)),raw_steps=sum(x['pair'] for x in selected),
                    known_steps=sum(x['source']>=0 for x in selected),
                    person_steps=sum(x['person'] for x in selected),
                    offline_person_steps=sum(x.get('offline_person',0) for x in selected),
                    frame_indices=' '.join(str(x['frame']) for x in selected)))
    table(out/'visual_windows.csv',clips,'track first last distinct raw_steps known_steps person_steps offline_person_steps frame_indices'.split())
    return dict(observations=len(records),rgb=len({r['frame'] for r in records}),tracks=len(by_track),
           windows=len(clips),outcomes=dict(Counter(r['outcome'] for r in records)),
           offline_eligible=sum('offline_scan' in r for r in records),
           offline_person=sum(r.get('offline_person',0) for r in records),
           shifts=[dict(dx=x,dy=y,raw=sum(q['raw_pair'] for q in sensitivity if (q['dx'],q['dy'])==(x,y)),
           person=sum(q['person_pair'] for q in sensitivity if (q['dx'],q['dy'])==(x,y))) for x,y in offsets])

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--mode',choices=['full'],required=True)
    a.add_argument('--split',choices=['validation'],required=True)
    a.parse_args()
    root=Path.cwd().parent
    out=root/('pass2' if (root/'pass1').exists() else 'pass1')
    out.mkdir()
    result=run(read(Path('config.json')),out)
    result['products']={f.name:checksum(f) for f in sorted(out.iterdir())}
    write_json(out/'summary.json',result)
    print(json.dumps(result,allow_nan=False))
