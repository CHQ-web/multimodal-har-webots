"""Screen remaining HKU recordings. Keep native poses. No cross-sensor assignments."""
from pose_sitting_round2 import screen_imports, CudaPose, checksum, write_json, cv2, np
from real_data import BASE
import json
ROOT=BASE/'processed/sitting_round3'
def run(d,model):
    s=screen_imports()
    im=np.load(d/'data.npz')['images']
    poses=[]; selected=set(); dense=set()
    with (d/'images.bin').open('rb') as f:
        for step in (15,1):
            ids=range(0,len(im),step) if step>1 else sorted(dense-selected)
            for i in ids:
                selected.add(i)
                f.seek(im[i,2])
                pic=cv2.imdecode(np.frombuffer(f.read(im[i,3]),np.uint8),1)
                assert pic.shape[:2]==(480,640),pic.shape
                for xy,score in zip(*model.body(pic),strict=True):
                    if not np.isfinite(xy).all() or not np.isfinite(score).all() or sum(score>=.3)<4:continue
                    poses.append(np.r_[i,xy.ravel(),score])
                    if step>1:
                        p=s.measurements(np.r_[i,xy.ravel()*.75,score])
                        if p and (p['sitting'] or p['loose']):
                            dense.update(range(max(0,i-40),min(len(im),i+41)))
                if len(selected)%600==0: print(d.name,len(selected),len(dense))
    a=np.array(poses).reshape(-1,52)
    a=a[np.argsort(a[:,0],kind='stable')]
    np.savez(d/'rtmo.npz',poses=a,selected=sorted(selected))
    a[:,1:35]*=.75
    empty=np.full(len(im),-1)
    tracks=s.tracks(a,dict(t=im[:,0],scan=empty,source=empty,age_ns=empty,beams=np.empty((0,7))),d.name)
    clear={str(k):[p['frame'] for p in v if p['clear'] and p['sitting']] for k,v in tracks.items()}
    clear={k:v for k,v in clear.items() if v}
    report=dict(scene=d.name,total=len(im),processed=len(selected),detections=len(a),device=model.info,
                clear=sum(map(len,clear.values())),track_frames=clear,sha=checksum(d/'rtmo.npz'))
    print(d.name,report['clear'],len(clear))
    write_json(d/'screen.json',report)
if __name__=='__main__':
    cv2.setNumThreads(1)
    model=CudaPose()
    model.body.pose_model.score_thr=.45
    for d in sorted(ROOT.glob('2025-*')):
        if (d/'export.json').exists() and not (d/'screen.json').exists():run(d,model)
