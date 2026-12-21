"""Re-extract a tracked person box without changing RTMO or the 25 Hz grid."""
from pathlib import Path
import csv
import hashlib
import cv2
import numpy as np
from evaluate_xrf_sitting import SOURCE, BASE, SOURCE_SHA, cohort, require, checked, read, checksum, write_json
from pose_xrf_sitting import video, ROOT

CACHE=BASE/'processed/xrf_f_diagnosis_v1'


def run():
    from challenge_visual import setup_detector
    import supervision as sv
    from association_variants import make_tracker
    d=cohort()
    summary=read(SOURCE/'summary.json')
    hashes=read(checked(SOURCE/'frame_hashes.json',summary['hashes']['frame_hashes.json']))
    with (SOURCE/'windows.csv').open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    CACHE.mkdir(parents=True,exist_ok=True)
    model=setup_detector()
    from rfdetr.assets.coco_classes import COCO_CLASSES
    cv2.setNumThreads(1)
    files={}
    for i,r in enumerate(rows):
        name=r['take']
        dst=CACHE/(name+'.npz')
        if not dst.exists():
            frames,_=video(checked(ROOT/'scene1'/(name+'.mkv'),r["sha"]))
            seq=d['frame'][i]
            raw={}
            for k in np.unique(seq):
                bgr=frames[k]
                require(hashlib.sha256(bgr).hexdigest()==hashes[name][k-int(r['start'])],"Wrong frame")
                pred=model.predict(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),threshold=.1)
                keep=np.array([COCO_CLASSES[int(c)]=="person" for c in pred.class_id],bool)
                raw[k]=pred.xyxy[keep],pred.confidence[keep]
            tracker=make_tracker(25)
            boxes=np.full((32,4),np.nan)
            ids=np.full(32,-1)
            for t,k in enumerate(seq):
                xy,conf=raw[k]
                tracks=tracker.update(sv.Detections(xyxy=xy.copy(),confidence=conf.copy(),
                                       class_id=np.ones(len(xy),dtype=int)))
                points=d["native_xy"][i,t,11:]
                matches=[(b,tid) for b,tid in zip(tracks.xyxy,tracks.tracker_id) if tid>=0 and
                         ((points>=b[:2])&(points<=b[2:])).all(1).sum()>=5]
                if len(matches)==1:
                    boxes[t],ids[t]=matches[0]
            tmp=dst.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez(f,boxes=boxes.astype(np.float32),ids=ids,frame=seq,sha=r['sha'])
            tmp.replace(dst)
        files[dst.name]=checksum(dst)
        if (i+1)%16==0: print('XRF55 boxes',i+1,flush=True)
    write_json(CACHE/'manifest.json',dict(sha=SOURCE_SHA,files=files,code=checksum(Path(__file__)),
              detector='RF-DETR Nano',tracker='ByteTrack',fps=25))
    print("Completed",len(files))

if __name__=='__main__':
    run()
