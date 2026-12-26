"""Recover multi-track candidates from complete validation videos. No test access."""
from pathlib import Path
from datetime import datetime
import sys
import time
import cv2
import numpy as np
import torch
from continuous_safer import videos,t
from pool_continuous import read_audit

BASE=t.RESULTS/"continuous_safer"
POOL=BASE/"pooled_20261226_214056"
PAIRS=[("200109","202749"),("202826","214007"),("205235","214020"),("211628","214034")]


def inputs():
    proof=t.read(POOL/"verification.json")
    t.require(proof["status"]=="PASS" and not proof["test_used"],"Wrong prior")
    for (a,b),h,s in zip(PAIRS,proof["audit"],videos(),strict=True):
        folder=BASE/("run_20261226_"+a)/("audit_20261226_"+b)
        t.checked(folder/"verification.json",h)
        d=read_audit(folder)
        t.require(s["sha"]==d["proof"]["source"],"Video mismatch")
        yield s,d


@torch.no_grad()
def recover(out):
    from prepare_safer_windows import CudaPose,extract_frame,prepared_frames
    from association_variants import make_tracker
    from challenge_visual import setup_detector
    from causal_occlusion_recovery import normalize_pose
    pose=CudaPose()
    detector=setup_detector()
    torch.set_float32_matmul_precision("high")

    class Selective:
        def run_image(self,image,tracks):
            if len(tracks)>1:
                return pose.run_image(image,tracks)
            return [dict(raw_track_id=r["track_id"],box=r["box"]) for r in tracks]

    start=time.perf_counter()
    receipt=[]
    for j,(s,d) in enumerate(inputs()):
        idx=np.flatnonzero(d["count"]>1)
        stop=int(idx[-1])+1 if len(idx) else 0
        path=t.checked(s["video"],s["sha"])
        file=out/f"multi{j}.npz"
        if not stop:
            receipt.append(dict(video=j,frames=0,multi=0))
            continue
        tracker=make_tracker(25)
        rows=[]
        matches=0
        for i,_,pts,image in prepared_frames(path,None):
            if i>=stop:
                break
            people=extract_frame(image,detector,tracker,Selective(),None)
            t.require(abs(d["pts"][i]-pts)<.001 and len(people)==d["count"][i],f"Count or time drift {j}/{i}")
            if len(people)==1:
                p=people[0]
                t.require(p["raw_track_id"]==d["tid"][i] and np.array_equal(p["box"],d["box"][i]),f"Anchor drift {j}/{i}")
                matches+=1
            elif len(people)>1:
                for p in people:
                    box=np.asarray(p["box"],dtype=np.float32)
                    rows.append((i,p["raw_track_id"],box,normalize_pose(box,p,"recovered")))
            if (i+1)%500==0:
                t.write_json(out/"progress.json",dict(video=j+1,frames=i+1,total=stop,elapsed=time.perf_counter()-start))
        t.require(len(rows)==d["count"][idx].sum() and matches==(d["count"][:stop]==1).sum(),"Missing rows")
        np.savez_compressed(file,**dict(zip(("tick","tid","box","x"),map(np.asarray,zip(*rows)))))
        receipt.append(dict(video=j,frames=stop,multi=len(idx),anchors=matches,candidates=len(rows),sha=t.checksum(file)))
        t.write_json(out/"completed.json",receipt)
    t.write_json(out/"verification.json",dict(status="PASS",test_used=False,engine=t.REV,files=receipt,
        prior=t.checksum(POOL/"verification.json"),script=t.checksum(Path(__file__)),elapsed=time.perf_counter()-start))


if __name__=="__main__":
    if len(sys.argv)>1:
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        recover(Path(sys.argv[1]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=t.RESULTS/"p_continuity"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
        out.mkdir(parents=True)
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(out)],t.HERE,timeout=14400)
        t.require((out/"verification.json").exists(),"Missing receipt")
        print("PASS",out)
