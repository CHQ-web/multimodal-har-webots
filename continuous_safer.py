"""Full-video development inference. No annotation enters the online loop."""
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import torch
from evaluate_stability import C,M,t,T,predictor
from extract_transition_v2 import plan
from rise_features import predict,score
from rise_stability import phase_features

S=t.RESULTS/"rise_stability/run_20261222_170322"
ARMS=["M4","N4","N5"]


def videos():
    return [s for s in plan()["scenes"] if "2023_normal_" in s["scene"] and
            any(e["old"]==2 and e["new"]==1 for e in s["events"])]


def weights():
    proof=t.read(S/"verification.json")
    ref=t.read(t.checked(C/"verification.json",proof["baseline"]))
    prior=t.read(t.checked(M/"verification.json",ref["baseline"]))
    receipt=t.read(T/"verification.json")
    for p in (proof,ref,prior,receipt):
        t.require(p["status"]=="PASS" and not p["test_used"] and p["engine"]==t.REV,"Reference changed")
    cfg=t.read(t.checked(T/"snapshot/config.json",receipt["snapshot"]["config.json"]))
    models=[v for v in cfg["models"] if v["group"]=="K3"]
    t.require([v["training_seed"] for v in models]==proof["seeds"],"Seeds")
    return (models,t.read(t.checked(M/"heads.json",prior["files"]["heads.json"]))["M4"],
            t.read(t.checked(C/"heads.json",ref["files"]["heads.json"])),
            t.read(t.checked(S/"phase.json",proof["files"]["phase.json"]))["head"])


class Policy:
    def __init__(self):
        self.on=False
        self.pos=self.neg=0

    def step(self,weak,strong,signal,transition):
        if strong==2:
            self.__init__()
            return 2
        gate,expert,recent=signal
        active=recent and gate>=np.log(1.5)
        vote=active and expert>=np.log(2) and strong==1
        walk=active and expert<=-np.log(2)
        self.pos=self.pos+1 if vote else 0
        self.neg=self.neg+1 if strong==0 else 0
        if self.pos>=(2 if expert>=np.log(4) else 3) and not transition:
            self.on=True
        if self.neg>=(2 if walk else 6):
            self.on=False
        return 1 if self.on else weak if vote else strong


def motion(box):
    center=(box[:,:2]+box[:,2:])/2
    return np.column_stack([np.diff(center,axis=0,prepend=center[:1])/[1280,720],
                            (box[:,2:]-box[:,:2])/[1280,720],np.ones(len(box))]).astype(np.float32)


def save(out,rows,elapsed,expected):
    arrays=dict(zip(("tick","pts","count","tid","box","x","pred","ms"),map(np.asarray,zip(*rows))))
    np.savez_compressed(out/"stream.npz",**arrays)
    t.require(len(rows)==expected and np.array_equal(arrays["tick"],np.arange(expected)),"Incomplete stream")
    t.write_json(out/"done.json",dict(frames=len(rows),seconds=elapsed,fps=len(rows)/elapsed,
        peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,sha=t.checksum(out/"stream.npz"),
        config=t.checksum(out/"config.json"),test_used=False))


@torch.no_grad()
def worker(out):
    from prepare_safer_windows import CudaPose,extract_frame,prepared_frames
    from association_variants import make_tracker
    from challenge_visual import setup_detector
    from causal_occlusion_recovery import normalize_pose
    cfg=t.read(out/"config.json")
    s=videos()[cfg["index"]]
    path=t.checked(s["video"],s["sha"])
    t.require(cfg["scene"]==s["scene"] and cfg["sha"]==s["sha"],"Scene changed")
    cap=cv2.VideoCapture(str(path))
    expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    t.require(cap.get(cv2.CAP_PROP_FPS)==25 and expected>7500,"Need a long 25 Hz recording")
    cap.release()
    pose=CudaPose()
    detector=setup_detector()
    torch.set_float32_matmul_precision(cfg["precision"])
    tracker=make_tracker(25)
    models,m4,heads,phase=weights()
    net=predictor(models[0])
    history=deque(maxlen=32)
    rows=[]
    last=None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=prev=time.perf_counter()
    for i,_,pts,image in prepared_frames(path,None):
        people=extract_frame(image,detector,tracker,pose,None)
        person=people[0] if len(people)==1 else None
        tid=person["raw_track_id"] if person else -1
        if tid<0 or last!=(i-1,tid):
            history.clear()
            n4,n5=Policy(),Policy()
        last=(i,tid)
        box=np.asarray(person["box"] if person else [0]*4,dtype=np.float32)
        x=normalize_pose(box,person,"recovered") if person else np.zeros((17,4),np.float32)
        pred=[-1]*3
        if tid>=0:
            history.append((x,box))
        if len(history)==32:
            z,boxes=map(np.stack,zip(*history))
            z=z[None].astype(np.float32)
            b=motion(boxes)[None]
            u,v=torch.from_numpy(z).cuda(),torch.from_numpy(b).cuda()
            v[...,2:4]=0
            p,d=predict(z,b,net(u,v)[None],m4,heads)
            g=score(phase_features(z,b),phase)[0]
            base,weak,strong=p[:,0,0]
            pred=[base,n4.step(weak,strong,d[:,0],False),n5.step(weak,strong,d[:,0],g>=0)]
        torch.cuda.synchronize()
        now=time.perf_counter()
        rows.append((i,pts,len(people),tid,box,x,pred,(now-prev)*1000))
        if len(rows)%250==0:
            t.write_json(out/"progress.json",dict(frames=len(rows),total=expected,seconds=now-start,
                valid=int(sum(r[6][0]>=0 for r in rows)),fps=len(rows)/(now-start)))
        prev=time.perf_counter()
    save(out,rows,time.perf_counter()-start,expected)


if __name__=="__main__":
    if sys.argv[1:2]==["--worker"]:
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            worker(Path(sys.argv[2]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        scenes=videos()
        for index in map(int,sys.argv[1:] or ["0"]):
            scene=scenes[index]
            out=t.RESULTS/"continuous_safer"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
            out.mkdir(parents=True)
            t.write_json(out/"config.json",dict(index=index,scene=scene["scene"],sha=scene["sha"],
                arms=ARMS,seed=2026,precision="high",engine=t.REV,script=t.checksum(Path(__file__)),test_used=False))
            print(out,flush=True)
            execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker",str(out)],t.HERE,timeout=14400)
            t.require((out/"done.json").exists(),"Missing receipt")
            print("PASS",out)
