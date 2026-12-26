"""Aggregate verified full recordings, counting only annotated, covered exposure."""
from pathlib import Path
import csv
import json
import sys
from datetime import datetime
import numpy as np
from continuous_safer import t,ARMS,videos
from continuous_metrics import metrics


def read_audit(folder):
    proof=t.read(folder/"verification.json")
    t.require(proof["engine"]==t.REV and proof["status"]=="PASS" and not proof["test_used"],"Invalid audit")
    for name,digest in proof["files"].items():
        t.checked(folder/name,digest)
    with np.load(t.checked(folder.parent/"stream.npz",proof["stream"])) as f:
        d=dict(f)
    with np.load(folder/"predictions.npz") as f:
        d.update(dict(f))
    with (folder/"events.csv").open(encoding="utf-8-sig") as f:
        events=list(csv.DictReader(f))
    d["time"]=t.read(folder/"timing.json")
    d["proof"]=proof
    d["events"]=events
    return d


def summarize(folders,out):
    items=[read_audit(f) for f in folders]
    seeds=items[0]["proof"]["seeds"]
    expected={s["sha"] for s in videos()}
    t.require(len(items)==len(expected)==4 and {a["proof"]["source"] for a in items}==expected,"Wrong recordings")
    for d in items:
        q=d["proof"]
        t.require(q["seeds"]==seeds and q["precision"]=="high" and q["arms"]==ARMS,"Protocol mismatch")
    joint={k:np.concatenate([a[k] for a in items]) for k in ("y","tid","ms","count")}
    y=joint["y"]
    seg=np.concatenate([d["segment"]+100000*i for i,d in enumerate(items)])
    pred=np.concatenate([d["pred"] for d in items],axis=-1)
    valid=pred[0,0]>=0
    t.require(np.all((pred>=0)==valid),"Coverage differs across arms")
    stats=[]
    matrices={}
    for j,seed in enumerate(seeds):
        for k,arm in enumerate(ARMS):
            r=metrics(pred[j,k],y,seg,joint["tid"])
            matrices[f"{arm}_{seed}"]=r.pop("confusion")
            stats.append(dict(seed=seed,arm=arm,**r))
    t.write_json(out/"confusion.json",matrices)
    t.write_rows(out/"per_seed.csv",stats)
    pool=[]
    for arm in ARMS:
        g=[r for r in stats if r["arm"]==arm]
        pool.append(dict(arm=arm,**{k:float(np.mean([r[k] for r in g])) for k in g[0] if k not in ("arm","seed")}))
    t.write_rows(out/"summary.csv",pool)
    rise=[dict(video=i,**r) for i,d in enumerate(items) for r in d["events"] if r["old"]=="2" and r["target"]=="1"]
    t.write_rows(out/"rise.csv",rise)
    events=[]
    for arm in ARMS:
        g=[r for r in rise if r["arm"]==arm]
        covered=[r for r in g if int(r["complete"])]
        t.require(len(g)==6*len(seeds) and covered,"Wrong rise cohort")
        events.append(dict(arm=arm,n=len(g),covered=len(covered),
            all_capped_ms=np.mean([int(r["delay_ms"]) for r in g]),
            complete_ms=np.mean([int(r["delay_ms"]) for r in covered]),
            confirmed=sum(int(r["confirmed"]) for r in covered),premature=sum(r["prior"]=="1" for r in covered),
            relapse=sum(r["walk_after"]=="1" for r in covered),first_walk=sum(r["first"]=="0" for r in covered)))
    t.write_rows(out/"rise_summary.csv",events)
    t.write_rows(out/"by_video.csv",[dict(video=i,**r) for i,f in enumerate(folders)
        for r in t.rows(f/"summary.csv")])
    labelled=y>=0
    timing=dict(frames=len(y),covered=int(valid.sum()),annotated=int(labelled.sum()),scored=int((valid&labelled).sum()),
        multiple=int(((joint["count"]>1)&labelled).sum()),absent=int(((joint["count"]==0)&labelled).sum()),
        warmup=int(((joint["count"]==1)&~valid&labelled).sum()),
        wall_seconds=sum(d["time"]["seconds"] for d in items),
        ms_median=float(np.median(joint["ms"])),ms_p95=float(np.percentile(joint["ms"],95)),
        peak_torch_mib=max(d["time"]["peak_torch_mib"] for d in items),
        differences=int(((pred[:,1]!=pred[:,2])&labelled).sum()))
    timing["fps"]=len(y)/timing["wall_seconds"]
    t.write_json(out/"timing.json",timing)
    t.write_json(out/"verification.json",dict(status="PASS",engine=t.REV,test_used=False,
        audit=[t.checksum(f/"verification.json") for f in folders],code=t.checksum(Path(__file__)),
        files={p.name:t.checksum(p) for p in out.iterdir()}))


if __name__=="__main__":
    folders=[Path(p).resolve() for p in sys.argv[1:]]
    out=t.RESULTS/"continuous_safer"/datetime.now().strftime("pooled_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    summarize(folders,out)
    print("PASS",out)
