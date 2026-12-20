"""Screen the stable seated prefix of A37. One candidate per distinct take."""
from fetch_xrf_sitting import ROOT,BASE
from pose_sitting_round2 import CudaPose,screen_imports
from real_data import checksum,write_json
import json,time,zlib,cv2,numpy as np
CACHE=BASE/'processed/sitting_round3/xrf55'
def video(path):
    cap=cv2.VideoCapture(str(path))
    assert cap.get(5)==15
    frames=[];ms=[]
    for i in range(36):
        ok,im=cap.read()
        assert ok and im.shape==(720,1280,3),path
        frames.append(im)
        ms.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    assert np.max(np.abs(np.array(ms)-ms[0]-np.arange(len(ms))*1000/15))<=2,(path,ms)
    return frames,np.array(ms)
def extract(p,model,s):
    pics,ms=video(p)
    pose=np.zeros((36,51),np.float32)
    status=np.full(36,-1)
    for i in [10,0,19]+[k for k in range(36) if k not in (10,0,19)]:
        xy,sc=model.body(pics[i])
        status[i]=0
        if len(xy)==1 and np.isfinite(xy).all() and np.isfinite(sc).all():
            pose[i]=np.r_[xy[0].ravel(),sc[0]]
            q=s.measurements(np.r_[i,xy[0].ravel()*.5,sc[0]])
            if q and q['sitting'] and q['clear']: status[i]=1
        if i==10 and not status[i]:break
    np.savez(CACHE/(p.stem+'.npz'),pose=pose,status=status,ms=ms,sha=checksum(p))
    return status
def run():
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True,parents=True)
    model=CudaPose()
    model.body.pose_model.score_thr=.45
    s=screen_imports()
    entries=json.loads((ROOT/'inventory.json').read_text(encoding='utf8'))['files']
    files=sorted(k for k in entries if '_37_' in k and 1<=int(k[-6:-4])<=14)
    n=0; ok=0
    write_json(CACHE/'config.json',dict(model='RTMO-s',device=model.info,threshold=.45,source_fps=15))
    for k in sorted(files,key=lambda k:k[-6:-4]):
        p=ROOT/'scene1'/k
        if not p.exists():continue
        if zlib.crc32(p.read_bytes())!=entries[k]['crc']:raise ValueError(k)
        cache=CACHE/(p.stem+'.npz')
        status=np.load(cache)['status'] if cache.exists() else extract(p,model,s)
        n+=1
        ok+=int(np.convolve(status==1,np.ones(20),mode='valid').max()==20)
        if n%19==0:print('takes',n,'stable 20+',ok,flush=True)
    print(n,ok)
if __name__=='__main__':run()
