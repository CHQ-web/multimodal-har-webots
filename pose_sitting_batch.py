"""Offline reference-guided triage. Not an input stream for HAR or tracking benchmarks."""
from pathlib import Path
import json,time
import numpy as np
import cv2
from real_data import BASE,checksum,write_json
from semantic2d_calibration import pair_scans,project,inside,read
from ost_semantic2d.model import Geometry,HEIGHT
from fetch_sitting_batch import DATA,SCENES
from prepare_safer_windows import CudaPose

CAL=BASE/'results/semantic2d_calibration_v1/summary.json'
SHIFT=-6.435438184857617

def prepare(d):
    meta=read(d/'export.json')
    for file in ['images.bin','data.npz','download.json']:
        if checksum(d/file)!=meta['hashes'][file]: raise ValueError(file)
    m=read(CAL)
    s=meta['scan']
    if any(m['scan'][k]!=v for k,v in s.items()): raise ValueError('laser geometry')
    if meta['camera'] and meta['camera']['K']!=m['raw_intrinsics']['K']: raise ValueError('intrinsics')
    g=Geometry(m)
    with np.load(d/'data.npz') as z:
        images=z['images']
        t,a=images.T[:2]
        st,sa=z['scan_t'].T
        raw,l,index=z['raw'],z['labels'],z['index']
    if np.any(np.diff(t)<=0): raise ValueError('image timestamps')
    j=pair_scans(t,a,st,sa,round(s['time_increment']*1080*1e9))
    k=j.clip(0)
    valid=(j>=0)&(index[k]>=0)
    i,b=np.nonzero((l[k]==4)&valid[:,None]&(raw[k]<=12)&(raw[k]>=.5))
    xyz=np.c_[g.cs[b]*raw[k[i],b,None],np.zeros(len(b))]
    uv=project(xyz,*g.params)+[0,SHIFT]
    foot=project(xyz-[0,0,HEIGHT],*g.params)+[0,SHIFT]
    keep=inside(uv,640,360)&np.isfinite(foot).all(1)
    targets=np.unique(i[keep])
    beams=np.c_[i,b,raw[k[i],b],uv,foot][keep]
    include=np.zeros(len(t),bool)
    for h in targets: include[max(0,h-20):h+21]=True
    selected=np.flatnonzero(include)
    counts=dict(frames=len(t),paired=int(sum(j>=0)),reference=int(sum(valid)),person=int(len(np.unique(i))),
                in_view=len(targets),rtmo=len(selected))
    print(meta['code'],counts,flush=True)
    np.savez(d/'projection.npz',t=t,scan=j,reference=valid,source=np.where(valid,index[k],-1),
             age_ns=np.where(j>=0,t-st[k],-1),beams=beams,selected=selected)
    write_json(d/'coverage.json',dict(counts=counts,shift=SHIFT,calibration=checksum(CAL),
               camera_info=bool(meta['camera']),export=checksum(d/'export.json'),projection=checksum(d/'projection.npz')))
    return images,selected

def run():
    cv2.setNumThreads(1)
    jobs=[]
    for code,name in SCENES.items():
        d=DATA/name
        if (d/'pose.json').exists(): continue
        jobs.append((code,d,*prepare(d)))
    if not jobs: return
    model=CudaPose()
    model.body.pose_model.score_thr=.45
    for code,d,images,selected in jobs:
        start=time.monotonic()
        rows=[]
        with (d/'images.bin').open('rb') as f:
            for n,i in enumerate(selected,1):
                _,_,off,size=images[i]
                f.seek(off)
                im=cv2.imdecode(np.frombuffer(f.read(size),np.uint8),cv2.IMREAD_COLOR)
                if im.shape!=(360,640,3): raise ValueError('wrong RGB size')
                poses,scores=model.body(im)
                for xy,score in zip(poses,scores,strict=True):
                    if np.isfinite(xy).all() and np.isfinite(score).all() and sum(score>=.3)>=4:
                        rows.append(np.r_[i,xy.ravel(),score])
                if n%400==0 or n==len(selected):
                    print(code,n,len(selected),len(rows),round(time.monotonic()-start,1),flush=True)
        np.save(d/'poses.npy',np.asarray(rows,float).reshape(-1,52))
        write_json(d/'pose.json',dict(code=code,frames=len(selected),detections=len(rows),threshold=.45,device=model.info,
                   poses=checksum(d/'poses.npy'),coverage=checksum(d/'coverage.json'),script=checksum(Path(__file__))))

if __name__=='__main__': run()
