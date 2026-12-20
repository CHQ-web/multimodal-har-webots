"""Use the project's frozen RTMO-s for dataset curation only."""
from fetch_sitting_round2 import ROOT,HK,TEMPLE,checksum,write_json
from prepare_safer_windows import CudaPose
from pathlib import Path
import cv2,json,sys
import numpy as np

def screen_imports():
    here=Path(__file__).resolve().parent
    sys.path[:0]=[str(here/p) for p in ('ost_batch_sitting','ost_semantic_windows','ost_floor_l9')]
    import screen
    return screen

def run(model,name):
    d=ROOT/name
    meta=json.loads((d/'export.json').read_text(encoding='utf8'))
    for k in ['images.bin','data.npz']:
        if checksum(d/k)!=meta['hashes'][k]: raise ValueError(k)
    images=np.load(d/'data.npz')['images']
    screen=screen_imports()
    selected=set()
    poses=[]
    def scan(ids):
        with (d/'images.bin').open('rb') as stream:
            for n,i in enumerate(ids,1):
                if i in selected: continue
                selected.add(i)
                o,size=images[i,2:4]
                stream.seek(o)
                image=cv2.imdecode(np.frombuffer(stream.read(size),np.uint8),1)
                pts,scores=model.body(image)
                for xy,score in zip(pts,scores,strict=True):
                    if np.isfinite(xy).all() and np.isfinite(score).all() and (score>=.3).sum()>=4:
                        poses.append(np.r_[i,xy.ravel(),score])
                if n%400==0 or n==len(ids): print(name,n,len(ids),len(poses),flush=True)
    # Full RGB for HKU. On the long corridor sequence sample every third frame first.
    scan(range(0,len(images),1 if name.startswith(HK) else 3))
    if name==TEMPLE:
        dense=set()
        for row in poses:
            q=screen.measurements(row)
            if q and (q['sitting'] or q['loose']):
                f=int(row[0]);dense.update(range(max(0,f-24),min(len(images),f+25)))
        scan(sorted(dense-selected))
    a=np.asarray(poses,float).reshape(-1,52)
    np.savez(d/'rtmo.npz',poses=a[np.argsort(a[:,0],kind='stable')],selected=sorted(selected))
    write_json(d/'rtmo.json',dict(sequence=name,frames=len(images),processed=len(selected),observations=len(poses),
               device=model.info,threshold=.45,model='RTMO-s',sha=checksum(d/'rtmo.npz'),export=checksum(d/'export.json')))
if __name__=='__main__':
    cv2.setNumThreads(1)
    model=CudaPose()
    model.body.pose_model.score_thr=.45
    for name in ([HK+'_end'] if '--tail' in sys.argv else [HK,TEMPLE]):
        if not (ROOT/name/'rtmo.json').exists(): run(model,name)
