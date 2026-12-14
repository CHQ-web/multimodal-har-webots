"""Extract only SAFER development windows, or smoke-test the installed stack without training."""
import argparse
import json
import os
import sys
import tempfile
import time
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from pathlib import Path

import cv2
import numpy as np
from causal_occlusion_recovery import normalize_pose
from masked_recovery_windows import window
from real_data import BASE, CLASSES, LAB, checksum, pose_root, prepare, safe_child, write_json

PROJECT = Path(__file__).resolve().parent


class CudaPose:
    """SAFER-only GPU inference using the same RTMO weights and crop policy."""
    def __init__(self):
        # Import PyTorch first to load its matching CUDA and cuDNN libraries.
        import torch
        target = PROJECT / ".venv-rtmo-cuda"
        if not torch.cuda.is_available() or not (target / "onnxruntime").is_dir():
            raise RuntimeError("CUDA or isolated GPU runtime unavailable. See REAL_DATA_PREPARATION.md")
        sys.path.insert(0, str(target))
        try:
            import onnxruntime as ort
        finally:
            sys.path.pop(0)
        if (not Path(ort.__file__).resolve().is_relative_to(target.resolve())
                or "CUDAExecutionProvider" not in ort.get_available_providers()):
            raise RuntimeError("GPU runtime did not load. Start a fresh Python process.")
        from rtmlib import Body
        self.body = Body(pose="rtmo",mode="lightweight",to_openpose=False,
                         backend="onnxruntime",device="cuda")
        session = self.body.pose_model.session
        if session.get_providers()[:1] != ["CUDAExecutionProvider"]:
            raise RuntimeError("RTMO failed to initialize CUDA. Refusing CPU fallback.")
        session.disable_fallback()
        self.info = dict(provider=session.get_providers()[0], runtime=ort.__version__,
                         gpu=torch.cuda.get_device_name(0))
        print("RTMO", self.info, flush=True)

    def run_image(self, image, tracks):
        """Apply the frozen worker's matching rules directly to a 720p BGR array."""
        from recover_occluded_pose import full_matches, crop_candidate, valid_count, skeleton_box
        if image.shape != (720,1280,3) or image.dtype != np.uint8:
            raise ValueError("Invalid RTMO input")
        self.body.pose_model.score_thr = .7
        kp,scores = self.body(image)
        valid = (scores >= .3).sum(axis=1) >= 4
        boxes = [np.asarray(t["box"], dtype=float) for t in tracks]
        matches = full_matches(boxes, {"keypoints":kp[valid], "scores":scores[valid]})
        missing = [i for i in range(len(boxes)) if i not in matches or valid_count(*matches[i]) < 6]
        sources = {i:"full" for i in matches}
        self.body.pose_model.score_thr = .5
        for i in sorted(missing,key=lambda j:-np.prod(boxes[j][2:]-boxes[j][:2])):
            others = [b for j,b in enumerate(boxes) if j!=i]
            used = [skeleton_box(*p) for j,p in matches.items() if j!=i and valid_count(*p)>=6]
            candidate,_ = crop_candidate(self.body,image,boxes[i],others,used)
            if candidate is not None:
                matches[i] = candidate
                sources[i] = "crop"
        poses = []
        for i,track in enumerate(tracks):
            k,s = matches.get(i,(np.zeros((17,2)),np.zeros(17)))
            s = np.where(np.isfinite(k).all(axis=1) & np.isfinite(s),s,0.)
            k = np.where(np.isfinite(k),k,0.)
            poses.append(dict(raw_track_id=track["track_id"],box=track["box"],
                              source=sources.get(i,"missing"),recovered=dict(
                                  keypoints=k.tolist(),scores=s.tolist(),valid_joints=valid_count(k,s))))
        return poses


def sample_times(spans):
    return sorted({t for a,b,_ in spans for t in range(((a+39)//40)*40,b,40)})


def frames25(video, times=None):
    """Keep the original causal clock. Retrieve BGR only for possible requested samples."""
    wanted=set(times) if times is not None else None
    cap=cv2.VideoCapture(str(video))
    last=None
    target=0
    previous=None
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot decode {video}")
        while cap.grab():
            t=cap.get(cv2.CAP_PROP_POS_MSEC)
            if not np.isfinite(t) or t<0 or (previous is not None and t<=previous) or (previous is None and t>100):
                raise ValueError("Missing, misaligned or nonmonotonic presentation timestamps")
            if previous is None:
                target=int(np.ceil(t/40))*40
            while target<t-1e-4:
                if last is not None and target-previous<80 and (times is None or target in wanted):
                    yield target//40,target,previous,last
                target+=40
            if times is not None:
                j=bisect_left(times,target)
                if j==len(times):
                    return
                # A source frame can serve only targets less than 80 ms later.
                if times[j]-t>=80:
                    previous,last=t,None
                    continue
            ok,last=cap.retrieve()
            if not ok or last is None:
                raise ValueError(f"Failed to retrieve frame at {t} ms")
            previous=t
        if last is not None and abs(target-previous)<1e-4 and (times is None or target in wanted):
            yield target//40,target,previous,last
        if previous is None:
            raise ValueError("No frames")
    finally:
        cap.release()


def prepared_frames(video,times):
    for i,t,source,image in frames25(video,times):
        yield i,t,source,cv2.resize(image,(1280,720))


def prefetch(frames):
    """Decode at most one sample ahead. Detection and tracking stay sequential."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=pool.submit(next,frames,None)
        while (item:=pending.result()) is not None:
            pending=pool.submit(next,frames,None)
            yield item


def extract_frame(image, detector, tracker, pose, tmp):
    from rfdetr.assets.coco_classes import COCO_CLASSES
    det=detector.predict(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),threshold=.1)
    keep=np.array([COCO_CLASSES[int(c)]=="person" for c in det.class_id],dtype=bool)
    tracked=tracker.update(det[keep])
    tracks=[dict(track_id=int(t),box=list(map(int,b))) for b,t in zip(tracked.xyxy,tracked.tracker_id)
            if t>=0]
    if not tracks:
        return []
    if tmp is None:
        return pose.run_image(image,tracks)
    if not cv2.imwrite(str(tmp),image,[cv2.IMWRITE_PNG_COMPRESSION,1]):
        raise OSError("Cannot stage RTMO frame")
    return pose.run(tmp,tracks)["poses"]


def stable_windows(records, spans, stride, rejects):
    """One tracked subject per window. Reject competing tracks, mixed labels and cut boundaries."""
    for a,b,y in spans:
        if y not in range(3):
            raise ValueError("Invalid class")
        start=(a+39)//40
        for end in range(start+31, b//40, stride):
            block=range(end-31,end+1)
            if any(i not in records or records[i][0]<a-1e-4 for i in block):
                rejects["time_gap_or_boundary"]+=1
                continue
            poses={i:records[i][1] for i in block}
            ids={p["raw_track_id"] for row in poses.values() for p in row}
            if len(ids)!=1 or any(len(row)>1 for row in poses.values()):
                rejects["ambiguous_subject"]+=1
                continue
            boxes={i:np.asarray(row[0]["box"],dtype=float) for i,row in poses.items() if row}
            joints={i:normalize_pose(box,poses[i][0],"recovered") for i,box in boxes.items()}
            pair, reason=window(boxes,joints,end)
            if reason:
                rejects[reason]+=1
                continue
            yield pair[0],pair[1],y,next(iter(ids)),end


def check_features(x,m):
    if x.shape!=(len(x),32,17,4) or m.shape!=(len(x),32,5):
        raise ValueError("Unexpected shape")
    if not np.isfinite(x).all() or not np.isfinite(m).all():
        raise ValueError("Invalid feature values")
    if not np.isin(x[...,3],[0,1]).all() or not np.isin(m[...,4],[0,1]).all() or (x[...,3]>m[...,4,None]).any():
        raise ValueError("Invalid masks")


def inference_test(records):
    import torch
    from masked_gcn_tcn import MaskedGCNTCN, ReferenceGCNTCN
    samples=[]
    ids={p["raw_track_id"] for _,ps in records.values() for p in ps}
    for tid in ids:
        single={i:(t,[p for p in poses if p["raw_track_id"]==tid]) for i,(t,poses) in records.items()}
        samples.extend(stable_windows(single,[(0,(max(records)+1)*40,0)],4,Counter()))
    if not samples:
        raise ValueError("Smoke clip supplied no complete window")
    x,m=[np.stack(z) for z in list(zip(*samples))[:2]]
    check_features(x,m)
    device="cuda" if torch.cuda.is_available() else "cpu"
    outputs={}
    with torch.inference_mode():
        for cls in (MaskedGCNTCN,ReferenceGCNTCN):
            pred=cls().to(device).eval()(torch.from_numpy(x).to(device),torch.from_numpy(m).to(device))
            if pred.shape!=(len(x),3) or not torch.isfinite(pred).all():
                raise ValueError("Invalid forward pass")
            outputs[cls.__name__]=list(pred.shape)
    return dict(purpose="unlabelled local video smoke only",training=False,device=device,
                frames=len(records),X=list(x.shape),motion=list(m.shape),outputs=outputs)


def run(base,smoke,budget,pose_device="cpu"):
    gpu = CudaPose() if pose_device == "cuda" else None
    from association_variants import make_tracker
    from benchmark_end_to_end import PoseWorker
    from challenge_visual import setup_detector
    out=pose_root(base,pose_device)
    out.mkdir(parents=True,exist_ok=True)
    if smoke:
        plan=[{"video":"test.mp4","intervals":[[0,1600,None]]}]
    else:
        prepare(base,"audit",budget)
        plan=json.loads((base/"manifests/safer_pilot.json").read_text(encoding="utf8"))["videos"]
        if not plan or not all(s["available"] for s in plan):
            raise ValueError("No verified development batch yet. Obtain SAFER access, then annotations and videos.")
        if any(s["split"] not in ("train","validation") or not s["video"].startswith(LAB) for s in plan):
            raise ValueError("Non-development source")
        groups=[{s["subject"] for s in plan if s["split"]==split} for split in ("train","validation")]
        if not all(groups) or groups[0]&groups[1]:
            raise ValueError("Subject split problem")
        for split in ("train","validation"):
            if {y for s in plan if s["split"]==split for _,_,y in s["intervals"]}!={0,1,2}:
                raise ValueError(f"Insufficient classes in {split}. Inspect pilot manifest.")
        out=out/checksum(base/"manifests/safer_pilot.json")[:16]
        out.mkdir(exist_ok=True)
    detector=setup_detector()
    samples={"train":[],"validation":[]}
    rejects=Counter()
    with (nullcontext(gpu) if gpu else PoseWorker()) as pose, tempfile.TemporaryDirectory(dir=out) as td:
        schedules=[sample_times(s["intervals"]) for s in plan]
        total=sum(map(len,schedules))
        completed=0
        started=time.monotonic()
        next_update=0
        for number,(s,times) in enumerate(zip(plan,schedules),1):
            path=PROJECT/"data/test.mp4" if smoke else safe_child(base/"datasets/SAFER_Activities",s["video"])
            spans=s["intervals"]
            tracker=None
            records={}
            last=-2
            with closing(prepared_frames(path,times)) as stream, closing(prefetch(stream) if gpu else stream) as frames:
                for i,t,source,image in frames:
                    if i!=last+1:
                        tracker=make_tracker(25)
                    records[i]=(source,extract_frame(image,detector,tracker,pose,None if gpu else Path(td)/"frame.png"))
                    last=i
                    now=time.monotonic()
                    if gpu and not smoke and (now>=next_update or len(records)==1):
                        count=completed+len(records)
                        status=dict(pid=os.getpid(),video=path.name,index=number,files=len(plan),
                                    frames=len(records),planned=len(times),processed=count,
                                    total=total,elapsed=now-started,updated=time.time())
                        try:
                            write_json(Path(td)/"progress.json",status)
                        except OSError as exc:
                            print("Progress unavailable:",exc,flush=True)
                        next_update=now+5
            completed+=len(records)
            if smoke:
                info=inference_test(records)
                info["pose_device"]=pose_device
                if gpu:
                    info["rtmo"]=gpu.info
                write_json(base/"results"/("visual_smoke_cuda.json" if gpu else "visual_smoke.json"),info)
                print(info)
                return
            split=s["split"]
            scene=f"safer_{split}_{path.stem}"
            for x,m,y,tid,end in stable_windows(records,spans,8 if split=="train" else 16,rejects):
                samples[split].append((x,m,y,tid,end,scene,s["subject"]))
            print(scene,len(records),flush=True)
    report=dict(classes=CLASSES,source="SAFER only",test_used=False,window_frames=32,fps=25,
                pilot_sha256=checksum(base/"manifests/safer_pilot.json"),rejected=dict(rejects),splits={})
    report["pose_device"]=pose_device
    if gpu:
        report["rtmo"]=gpu.info
        report["input_pipeline"]="selective_bgr_prefetch_in_memory"
    for split,batch in samples.items():
        if {r[2] for r in batch}!={0,1,2}:
            raise ValueError(f"{split} missing usable classes. Rejections: {rejects}")
        data={k:np.stack(v) for k,v in zip(("X","motion","y","track","end","scene","subject"),zip(*batch))}
        check_features(data["X"],data["motion"])
        path=out/f"{split}.npz"
        temp=out/f"{split}.tmp.npz"
        np.savez_compressed(temp,**data)
        temp.replace(path)
        report["splits"][split]=dict(samples=len(batch),by_class=np.bincount(data["y"]).tolist(),sha256=checksum(path))
    write_json(out/"windows.json",report)
    print("Development windows only:",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=BASE)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--pose-device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--budget-gib",type=float,default=10)
    args=parser.parse_args()
    run(args.root.resolve(),args.smoke,args.budget_gib,args.pose_device)
