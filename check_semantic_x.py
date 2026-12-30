"""Post-hoc sensitivity only. Require the existing W4 rise-and-settle guard to arm X5."""
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
from run_semantic_x import ROOT,t
from semantic_x_eval import REFERENCE,LOCK
from semantic_x_stream import REF,ROOT as TRACK,LOCK as PLOCK,candidates,inputs,route,windows
from semantic_w_policy import filter_motion
from semantic_x_policy import evidence,hold
from report_semantic_r import rows
from train_safer_gcn_tcn import write_rows
from continuous_metrics import boundaries


def checked(folder,task):
    v=t.read(folder/"verification.json")
    t.require(folder.parent==ROOT.resolve() and v["status"]=="PASS" and v["task"]==task and
              v["engine"]==t.REV and v["reference"]==LOCK and not v["test_used"],"Invalid source")
    for k,h in v["files"].items():
        t.checked(folder/k,h)
    return v


def evaluate(short,long,out):
    a,b=checked(short,"full"),checked(long,"stream")
    t.require(a["seeds"]==b["seeds"],"Seed mismatch")
    w=t.read(t.checked(REFERENCE/"verification.json",LOCK))
    keep={(r["case"],r["event"],r["step"]):int(r["guard"]) for r in rows(t.checked(
        REFERENCE/"flags.csv",w["files"]["flags.csv"])) if r["arm"]=="W4"}
    cues={(r["case"],r["event"],r["step"]):r for r in rows(short/"flags.csv")}
    pairs=rows(short/"transition_details.csv")
    base={(r["case"],r["event"],r["seed"]):r for r in pairs if r["arm"]=="X5"}
    short_changes=[]
    for r in pairs:
        if r["arm"]!="X0":
            continue
        key=r["case"],r["event"],r["seed"]
        raw=list(map(int,(r["pre"]+" "+r["trace"]).split()))
        ix=[(key[0],key[1],str(i)) for i in range(32-len(raw),32)]
        risk=[keep[k] for k in ix]
        budget=[int(cues[k]["budget"]) for k in ix]
        target=base[key]
        orig=list(map(int,(target["pre"]+" "+target["trace"]).split()))
        np.testing.assert_array_equal(hold("X5",raw,[cues[k]["risk"]=="True" for k in ix],budget),orig)
        y=hold("X5",raw,risk,budget)
        short_changes.append(dict(case=key[0],event=key[1],seed=key[2],vs_x5=int((y!=orig).sum())))
    write_rows(out/"short_check.csv",short_changes)
    ref=t.read(t.checked(REF/"verification.json",PLOCK))
    proof=t.read(t.checked(TRACK/"verification.json",ref["reference"]))
    t.require(b["source"]==PLOCK and not proof["test_used"],"P4")
    stats,edits,events=[],[],[]
    for j,(s,d) in enumerate(inputs()):
        with np.load(long/f"video{j+1}.npz") as f:
            pred=f["pred"]
            np.testing.assert_array_equal(f["y"],d["y"])
        r=route(d,candidates(TRACK,proof,j,d),"P4")
        ends,x,m=windows(r)
        mm,flags=filter_motion("W4",x,m)
        signal=evidence(x,mm,flags)
        split=(np.diff(ends)!=1)|(np.diff(r["segment"][ends])!=0)|(np.diff(r["tid"][ends])!=0)
        chunks=np.split(np.arange(len(ends)),np.flatnonzero(split)+1)
        for l,seed in enumerate(a["seeds"]):
            raw=pred[0,l]
            p=raw.copy()
            for ix in chunks:
                q=raw[ends[ix]]
                budget=signal["budget"][ix]
                np.testing.assert_array_equal(hold("X5",q,signal["risk"][ix],budget),pred[5,l,ends[ix]])
                p[ends[ix]]=hold("X5",q,flags["guard"][ix],budget)
            y=d["y"]
            ok=(y>=0)&(raw>=0)
            stats.append(dict(video=j+1,seed=seed,correct_walk=((p==0)&(y==0)).sum(),
                correct_stand=((p==1)&(y==1)).sum(),losses=(ok&(raw==y)&(p!=y)).sum(),
                gains=(ok&(raw!=y)&(p==y)).sum(),held=(raw!=p).sum()))
            for k in np.flatnonzero((raw!=pred[5,l])|(raw!=p)):
                edits.append(dict(video=j+1,seed=seed,index=k,pts=d["pts"][k],truth=y[k],
                                  original=raw[k],x5=pred[5,l,k],guarded=p[k]))
            for e in boundaries(p,d["pts"],r["segment"],s["events"]):
                events.append(dict(video=j+1,seed=seed,**e))
    write_rows(out/"stream_check.csv",stats)
    write_rows(out/"edits.csv",edits)
    write_rows(out/"events.csv",events)
    t.write_json(out/"verification.json",dict(status="PASS",task="exploratory",test_used=False,engine=t.REV,
        short=t.checksum(short/"verification.json"),stream=t.checksum(long/"verification.json"),
        script=t.checksum(Path(__file__)),files={p.name:t.checksum(p) for p in out.iterdir()}))


if __name__=="__main__":
    short,long=(Path(p).resolve() for p in sys.argv[1:3])
    if len(sys.argv)==3:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        path=ROOT/datetime.now().strftime("check_%Y%m%d_%H%M%S_%f")
        path.mkdir(parents=True)
        print(path,flush=True)
        execute([sys.executable,"-B",str(Path(__file__).resolve()),str(short),str(long),str(path)],t.HERE,timeout=600)
        t.require(t.read(path/"verification.json")["status"]=="PASS","Incomplete")
    else:
        path=Path(sys.argv[3]).resolve()
        t.require(path.parent==ROOT.resolve() and not any(path.iterdir()),"Fresh output required")
        evaluate(short,long,path)
