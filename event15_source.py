"""Match the exact 25 Hz presentation clock and audit the frozen pose cache."""
from pathlib import Path
import cv2
import numpy as np
from semantic_r_speed import T,t,write_rows
from extract_transition_v2 import load_spans,changes

SHA="5f2cc20c9ba278896992806495c486daf75cdea2b64f56b9d570e9061449d5fa"


def source():
    rec=t.read(T/"verification.json")
    cfg=t.read(t.checked(T/"snapshot/config.json",rec["snapshot"]["config.json"]))
    root=Path(cfg["input"]).parent.parent
    r=t.read(t.checked(root/"receipt.json",SHA))
    t.require(not r["test_used"] and not rec["test_used"],"Validation only")
    plan=t.read(t.checked(root/"plan.json",r["plan"]))
    e=t.read(T/"events.json")[15]
    t.require(e["event"]==15 and e["action"]=="Sitting->Standing" and
              e["bridge"]=="getting_up" and e["domain"]=="SAFER","Event mismatch")
    v=next(a for a in plan["scenes"] if a["scene"]==e["scene"])
    spans=load_spans(t.checked(Path(v["annotation"]),v["annotation_sha"]))
    t.require(any(all(e[k]==a[k] for k in a) for a in changes(spans)),"Annotation mismatch")
    path=root/(e["scene"]+".npz")
    with np.load(t.checked(path,r["files"][path.name]["sha"])) as f:
        use=(f["tick"]>=e["tick"]-38)&(f["tick"]<=e["tick"]+31)
        d={k:f[k][use] for k in f.files}
    np.testing.assert_array_equal(d["tick"],e["tick"]+np.arange(-38,32))
    t.require(np.searchsorted(d["pts"],e["start"]-.0001)==38,"PTS boundary")
    return v,e,d


def audit(folder):
    from prepare_safer_windows import CudaPose,prepared_frames
    from association_variants import make_tracker
    from challenge_visual import setup_detector
    from causal_occlusion_recovery import normalize_pose
    from rfdetr.assets.coco_classes import COCO_CLASSES
    v,e,d=source()
    path=t.checked(Path(v["video"]),v["sha"])
    pose=CudaPose()
    net=setup_detector()
    tracker=make_tracker(25)
    frames,rows=[],[]
    for i,(tick,_,pts,image) in enumerate(prepared_frames(path,(40*d["tick"]).tolist())):
        t.require(tick==d["tick"][i] and abs(pts-d["pts"][i])<.01,"Unaligned frame")
        det=net.predict(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),threshold=.1)
        det=det[np.array([COCO_CLASSES[int(c)]=="person" for c in det.class_id],bool)]
        conf=max(det.confidence,default=0.)
        tr=tracker.update(det)
        tracks=[dict(track_id=int(k),box=list(map(int,b))) for b,k in zip(tr.xyxy,tr.tracker_id) if k>=0]
        old=d["box"][i]
        x=d["x"][i]
        n=int(d["count"][i])
        found=len(tracks)==1
        diff=int(np.max(abs(old-tracks[0]["box"]))) if found else None
        p=pose.run_image(image,tracks)[0] if found else None
        alt=normalize_pose(np.asarray(p["box"],np.float32),p,"recovered") if p else np.zeros_like(x)
        scores=p["recovered"]["scores"] if p else [None]*17
        c=(old[:2]+old[2:])/2
        h=old[3]-old[1]
        xy=x[:,:2]*h+c
        r=dict(step=i-38,tick=tick,pts_ms=pts,relative_ms=round(pts-e["start"],3),
               label="Sitting" if pts<e["old_stop"] else "getting_up" if pts<e["start"] else "Standing",
               count=n,track=d["tid"][i],detections=len(det),best_score=conf,replay_count=len(tracks),
               box_error_px=diff,replay_pose=p["source"] if p else "none",
               joint_mask_changes=int(np.count_nonzero(x[:,3]!=alt[:,3])),
               max_pose_diff=float(abs(x-alt).max()),visible=int(x[:,3].sum()),
               cx=c[0] if n else None,cy=c[1] if n else None,height=h if n else None,
               bottom=old[3] if n else None)
        for j in range(17):
            r[f"j{j}_score"]=x[j,2] if x[j,3] else None
            r[f"j{j}_raw"]=scores[j]
            for axis,k in enumerate("xy"):
                r[f"j{j}_{k}"]=xy[j,axis] if x[j,3] else None
        rows.append(r)
        if n:
            cv2.rectangle(image,tuple(old[:2].astype(int)),tuple(old[2:].astype(int)),(238,232,0),2)
            for j,k in [(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]:
                if x[j,3] and x[k,3]:
                    cv2.line(image,tuple(xy[j].astype(int)),tuple(xy[k].astype(int)),(10,237,255),2)
            for point,show in zip(xy,x[:,3]):
                if show:
                    cv2.circle(image,tuple(point.astype(int)),3,(33,30,245),-1)
        tile=image[80:580,590:1090].copy()
        cv2.rectangle(tile,(0,0),(499,35),(35,29,14),-1)
        cv2.putText(tile,f"{i-38:+d}  {pts-e['start']:+.0f}ms  {r['label']}  J={r['visible']}",
                    (8,25),cv2.FONT_HERSHEY_SIMPLEX,.63,(255,255,255),1,cv2.LINE_AA)
        frames.append(tile)
    t.require(len(frames)==70,"Missing frames")
    write_rows(folder/"frames.csv",rows)
    for start in range(0,70,10):
        grid=np.vstack([np.hstack(frames[j:j+5]) for j in (start,start+5)])
        t.require(cv2.imwrite(str(folder/f"sheet_{start//10}.jpg"),cv2.resize(grid,(1500,600),
                  interpolation=cv2.INTER_AREA)),"Local preview")
    return dict(source=SHA,video=v["sha"],annotation=v["annotation_sha"],frames=len(rows),
                same_boxes=sum(r["box_error_px"]==0 for r in rows),
                changed_joints=sum(r["joint_mask_changes"] for r in rows))
