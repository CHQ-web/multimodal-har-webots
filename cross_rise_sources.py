"""Read local RGB only. Select takes without model output, leave reserved data closed."""
import zlib
import cv2
import numpy as np
from run_cross_rise import BASE,t
from report_semantic_r import rows


def xrf():
    folder=BASE/"datasets/XRF55_Sitting/scene1"
    used={r["take"] for r in rows(t.RESULTS/"sitting_round3/windows.csv")}
    t.require(len(used)==112,"Seated subset drift")
    choices={}
    for p in sorted(folder.glob("??_37_??.mkv")):
        who,act,n=p.stem.split("_")
        if 1<=int(n)<=14 and p.stem not in used:
            choices.setdefault(who,p)
    t.require(len(choices)==19,"XRF subject coverage")
    return list(choices.values())


def videos(task):
    if task=="xrf":
        return xrf()
    from cross_rise_labels import msr_files
    return msr_files()


def read_video(p):
    meta=t.read((p.parent.parent if p.suffix==".mkv" else p.parent)/"inventory.json")["files"][p.name]
    t.require(zlib.crc32(p.read_bytes())==meta["crc"],"Source checksum")
    cap=cv2.VideoCapture(str(p))
    fps=cap.get(5)
    t.require(fps in (15,30),"Unexpected clock")
    images=[]
    while True:
        ok,img=cap.read()
        if not ok:
            break
        images.append(img)
    cap.release()
    t.require(len(images)>20,"Short stream")
    return images,fps


def resized(img):
    h,w=img.shape[:2]
    k=min(1280/w,720/h)
    a=cv2.resize(img,(round(w*k),round(h*k)))
    u,v=a.shape[:2]
    return cv2.copyMakeBorder(a,(720-u)//2,720-u-(720-u)//2,(1280-v)//2,1280-v-(1280-v)//2,cv2.BORDER_CONSTANT)


def extract(folder,task):
    from prepare_safer_windows import CudaPose,extract_frame
    from challenge_visual import setup_detector
    from association_variants import make_tracker
    from causal_occlusion_recovery import normalize_pose
    cv2.setNumThreads(1)
    paths=videos(task)
    pose=CudaPose()
    detector=setup_detector()
    data=[]
    for i,p in enumerate(paths):
        imgs,fps=read_video(p)
        tracker=make_tracker(int(fps))
        records=[]
        for j,img in enumerate(imgs):
            people=extract_frame(resized(img),detector,tracker,pose,None)
            for r in people:
                b=np.array(r["box"],np.float32)
                records.append((j,r["raw_track_id"],b,normalize_pose(b,r,"recovered")))
        t.require(len(records)>0,"No detection throughout recording")
        np.savez_compressed(folder/f"take_{i:02}.npz",**dict(zip(("index","tid","box","x"),map(np.asarray,zip(*records)))))
        data.append(dict(index=i,clip=p.stem,sha=t.checksum(p),frames=len(imgs),fps=fps,
                         detected=len(set(r[0] for r in records))))
        t.write_json(folder/"progress.json",data)
    return dict(takes=len(data),source=task)
