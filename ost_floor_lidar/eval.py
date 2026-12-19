"""Prediction-only Semantic2D replay. Official semantic labels are never inputs."""
from collections import Counter
from pathlib import Path
import argparse
import json
import csv
import numpy as np
from geometry import Geometry, match, timings
from model import GROUPS, gate
from real_data import checksum, write_json, table


def require(value, msg):
    if not value:
        raise ValueError(msg)


def legs(person, spot, floor):
    xy=np.array(person['keypoints'])
    mask=person['mask']
    result={}
    for side,k in [('left',13),('right',14)]:
        if not mask[k] or not mask[k+2]:
            continue
        knee,ankle=xy[k],xy[k+2]
        v=knee-ankle
        u=np.clip((spot-ankle)@v/max(v@v,1e-9),0,1)
        result[side]=(np.linalg.norm(spot-(ankle+u*v)),np.linalg.norm(spot-knee),
                      np.linalg.norm(spot-ankle),np.linalg.norm(floor-ankle))
    if not result:
        return {}
    side=min(result,key=lambda k:result[k][0])
    return dict(side=side,**dict(zip(['shank_px','knee_px','ankle_px','floor_ankle_px'],result[side])))


def replay(cfg,dst):
    files={}
    for k,b in cfg['files'].items():
        files[k]=Path(b['path'])
        require(checksum(files[k])==b['sha'],'Changed '+k)
    meta=json.loads(files['model'].read_text(encoding='utf8'))
    g=Geometry(meta)
    shift=cfg['shift']
    dt=meta['scan']['time_increment']
    with np.load(files['scans']) as z:
        r,valid,st,sa=(z[k] for k in ('raw','valid','stamp_ns','arrival_ns'))
    ids,t,ar,scan=np.loadtxt(files['sync'],delimiter=',',skiprows=1,usecols=(0,1,2,3),dtype=np.int64).T
    require(len(ids)==cfg['frames'] and np.array_equal(ids,np.arange(len(ids))) and
            np.all(np.diff(t)>0) and r.shape==(cfg['count'],1081),'Dimensions')
    live=timings(t,ar,st,sa,round(dt*1080*1e9))[0]
    require(np.array_equal(live,scan),'Online sync changed')
    hist={p+k:{} for p in ('','A_') for k in GROUPS}
    rows=[]
    candidates=[]
    used=set()
    with files['pose'].open(encoding='utf8') as f, files['baseline'].open(encoding='utf8') as a:
        for i,(line,base) in enumerate(zip(f,a,strict=True)):
            frame,original=json.loads(line),json.loads(base)
            for obj in (frame,original):
                require((obj['frame'],obj['rgb_ns'],obj['arrival_ns'],obj['scan_index'])==
                        (i,t[i],ar[i],scan[i]),'Pose clock mismatch')
            tracks=frame['tracks']
            require(len(tracks)==len(original['tracks'])==len({q['track_id'] for q in tracks}),'Tracks')
            if not tracks:
                continue
            boxes=np.array([p['box'] for p in tracks])
            j=int(scan[i])
            clusters=g.clusters(r[j],valid[j]) if j>=0 else np.empty((0,10))
            assignments=match(boxes,clusters,shift) if j>=0 else [('no_scan',None,None,None)]*len(tracks)
            for person,prev_pose,(status,q,cost,margin) in zip(tracks,original['tracks'],assignments,strict=True):
                tid=person['track_id']
                require(tid==prev_pose['track_id'] and person['box']==prev_pose['box'],'Changed detection')
                focus=cfg['floor']==8 and tid==41
                row=dict(frame=i,track_id=tid,rgb_ns=int(t[i]),scan=j,status=status,
                         joints=sum(person['mask']),lower=sum(person['mask'][11:]),source=person['source'])
                if focus:
                    x,y,X,Y=person['box']
                    for h,cl in enumerate(clusters):
                        u,v=cl[6:8]+[0,shift]
                        if x<=u<=X and y<=v<=Y:
                            fu,fv=cl[8:]+[0,shift]
                            candidates.append(dict(frame=i,scan=j,start_beam=int(cl[0]),end_beam=int(cl[1]),
                                beam=int(cl[2]),range_m=cl[3],u=u,v=v,floor_u=fu,floor_v=fv,
                                selected=int(q==h and status=='accepted'),
                                **legs(person,np.array([u,v]),np.array([fu,fv]))))
                if q is not None:
                    left,right,k,d,lx,ly,u,v,fu,fv=clusters[q]
                    age=(int(t[i])-int(st[j])-round(k*dt*1e9))/1e6
                    row.update(start_beam=int(left),end_beam=int(right),beam=int(k),range_m=d,
                               laser_x=lx,laser_y=ly,u=u,v=v+shift,floor_u=fu,floor_v=fv+shift,
                               score_cost=cost,margin=margin,beam_age_ms=age,
                               **legs(person,np.array([u,v+shift]),np.array([fu,fv+shift])))
                if status=='accepted':
                    require(0<=age<=50 and sa[j]<=ar[i] and (i,int(k)) not in used,'Invalid match')
                    used.add((i,int(k)))
                for prefix,p in [('',person),('A_',prev_pose)]:
                    for key in GROUPS:
                        label=prefix+key
                        if status!='accepted':
                            row[label]='base_reject'
                            continue
                        state=hist[label]
                        action,value=gate(key,p,d,cost,margin,int(t[i]),state.get(tid))
                        row[label]=action
                        if key=='L5':
                            row[label+'_score']=value
                        if action=='accept':
                            state[tid]=(i,int(t[i]),d)
                rows.append(row)
    require(i+1==cfg['frames'] and len(rows)==cfg['rows'],'Incomplete output')
    for fname,data in [('decisions',rows),('id41_candidates',candidates)]:
        if data:
            table(dst/(fname+'.csv'),data,list(dict.fromkeys(k for r in data for k in r)))
    summary={}
    for label in hist:
        prev={}
        jump=adj=0
        actions=Counter()
        for row in rows:
            actions[row[label]]+=1
            if row[label]!='accept':
                continue
            last=prev.get(row['track_id'])
            if last and last['frame']==row['frame']-1 and row['rgb_ns']-last['rgb_ns']<=150000000:
                adj+=1
                jump+=int(abs(row['range_m']-last['range_m'])>.5)
            prev[row['track_id']]=row
        summary[label]=dict(actions=actions,accepted=actions['accept'],coverage=actions['accept']/len(rows),
                            adjacent=adj,jumps=jump,track_ids=len(prev))
    return dict(floor=cfg['floor'],rows=len(rows),frames=len(t),groups=summary,
                status=Counter(r['status'] for r in rows),l1_coverage=summary['L1']['coverage'],
                development_only=True,verified_for_fusion=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['full'],required=True)
    p.add_argument('--split',choices=['validation'],required=True)
    p.parse_args()
    root=Path.cwd().parent
    dst=root/('pass2' if (root/'pass1').exists() else 'pass1')
    dst.mkdir()
    summary=replay(json.loads(Path('config.json').read_text(encoding='utf8')),dst)
    summary['products']={f.name:checksum(f) for f in sorted(dst.iterdir())}
    write_json(dst/'summary.json',summary)
    print(json.dumps(summary,allow_nan=False))
