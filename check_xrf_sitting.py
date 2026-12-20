"""Curation checks per independent take. No subject identification from appearance."""
from pose_xrf_sitting import ROOT,CACHE,BASE,checksum,write_json,video,np,json,cv2
from concurrent.futures import ThreadPoolExecutor
import hashlib,sys
QC=CACHE/'checked'
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def screen(p):
    dest=QC/(p.stem+'.json')
    if dest.exists(): return read(dest)
    d=np.load(p)
    path=ROOT/'scene1'/(p.stem+'.mkv')
    if str(d['sha'])!=checksum(path):raise ValueError(path)
    rec=dict(take=p.stem,subject=p.stem[:2],eligible=False,reason='pose_or_boundary',sha=str(d['sha']))
    poses=d['pose']
    for start in range(5):
        ix=np.arange(start,start+32)
        if not (d['status'][ix]==1).all():continue
        a=poses[ix]
        xy=a[:,:34].reshape(-1,17,2)
        sc=a[:,34:]
        valid=(sc>=.3)&(xy>0).all(2)&(xy<[1280,720]).all(2)
        h=np.median(np.ptp(xy[:,[5,6,11,12,13,14,15,16],1],axis=1))
        hips=xy[:,11:13].mean(1)
        drift=np.linalg.norm(np.ptp(hips,axis=0))/h
        sep=[np.min(np.linalg.norm(xy[:,i]-xy[:,i+1],axis=1))/h for i in (13,15)]
        torso=xy[:,5:7].mean(1)
        torso_change=np.linalg.norm(np.ptp(torso,axis=0))/h
        rec.update(start=start,min_joints=int(valid.sum(1).min()),min_leg=round(float(sc[:,11:].min()),4),
                   hip_delta=round(float(drift),4),upper_delta=round(float(torso_change),4),
                   leg_separation=round(float(min(sep)),4))
        if drift>.045 or torso_change>.09 or sc[:,11:].min()<.75 or min(sep)<.08 or valid.sum(1).min()<14:
            rec['reason']='motion_or_visibility'
            continue
        pics,ms=video(path)
        assert np.array_equal(d['ms'],ms)
        hashes=[hashlib.sha256(pic).hexdigest() for pic in pics]
        starts=[start]
        for off in range(start+1,5):
            if (d['status'][off:off+32]==1).all(): starts.append(off)
        rec['unique']=len(set(hashes[start:start+32]))
        if rec['unique']!=32:
            rec['reason']='duplicate_frame'
            if max(len(set(hashes[o:o+32])) for o in starts)<32:break
            continue
        rec.update(eligible=True,reason='pending_review',hashes=hashes[start:start+32])
        j=start+15
        crop=poses[j,:34].reshape(-1,2)
        cx,cy=np.rint((crop.min(0)+crop.max(0))/2).astype(int)
        r=min(350,round(h*.87))
        cy=max(r,min(720-r,cy))
        cx=max(r,min(1280-r,cx))
        pic=pics[j][cy-r:cy+r,cx-r:cx+r]
        assert cv2.imwrite(str(QC/(p.stem+'.jpg')),cv2.resize(pic,(150,150),interpolation=cv2.INTER_AREA))
        break
    write_json(dest,rec)
    return rec
def check(limit):
    if not 1<=limit<=14:raise ValueError('out of training split')
    from collections import Counter
    QC.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    files=[p for p in sorted(CACHE.glob('*.npz')) if int(p.stem[-2:])<=limit]
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(screen,files))
    print(len(rows),Counter(r['reason'] for r in rows),Counter(r['subject'] for r in rows if r['eligible']))
if __name__=='__main__': check(int(sys.argv[1]) if len(sys.argv)>1 else 14)
