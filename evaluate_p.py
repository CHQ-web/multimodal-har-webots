"""Paired N5 replay on four continuous development videos with five frozen seeds."""
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from continuous_safer import weights,predictor,predict,phase_features,score
from continuous_metrics import metrics,boundaries
from p_candidates import inputs,POOL,t
from p_continuity import route,windows,ARMS
from rise_stability import run


def candidates(root,proof,j,d):
    entry=proof["files"][j]
    out=defaultdict(list)
    if entry["multi"]:
        with np.load(t.checked(root/f"multi{j}.npz",entry["sha"])) as a:
            for i,tid,b,x in zip(a["tick"],a["tid"],a["box"],a["x"],strict=True):
                out[int(i)].append((tid,b,x))
    t.require(set(out)==set(np.flatnonzero(d["count"]>1)) and
              all(len(items)==d["count"][i] for i,items in out.items()),"Incomplete candidates")
    return out


def infer(r,nets,m4,heads,phase):
    ends,z,b=windows(r)
    u,v=torch.from_numpy(z).cuda(),torch.from_numpy(b).cuda()
    v[...,2:4]=0
    logits=np.stack([net(u,v) for net in nets])
    raw,d=predict(z,b,logits,m4,heads)
    h=score(phase_features(z,b),phase)
    t.require(np.isfinite(logits).all() and np.isfinite(d).all() and np.isfinite(h).all(),"Bad scores")
    y=np.full((len(nets),len(r["tid"])),-1,dtype=np.int8)
    # Freeze policy state across a bridged gap, restart on a new segment.
    for ix in np.split(np.arange(len(ends)),np.flatnonzero(np.diff(r["segment"][ends]))+1):
        for j in range(len(nets)):
            y[j,ends[ix]]=run(raw[1,j,ix],raw[2,j,ix],d[:,ix].T,h[ix],"N5")
    return y


def paired(pred,ref,y,seg,track):
    r=metrics(pred,y,seg,track)
    valid=(y>=0)&(pred>=0)
    new=valid&(ref<0)
    common=valid&(ref>=0)
    r.update(extra=int(new.sum()),extra_correct=int((pred[new]==y[new]).sum()),
             common_accuracy=float(np.mean(pred[common]==y[common])),
             lost=int(((ref>=0)&(y>=0)&(pred<0)).sum()),
             full=int((pred>=0).sum()))
    return r


@torch.no_grad()
def worker(root,out):
    proof=t.read(root/"verification.json")
    t.require(proof["engine"]==t.REV and proof["status"]=="PASS" and not proof["test_used"] and
              proof["prior"]==t.checksum(POOL/"verification.json"),"Unverified extraction")
    torch.set_float32_matmul_precision("high")
    models,m4,heads,phase=weights()
    seeds=[c["training_seed"] for c in models]
    nets=[predictor(c) for c in models]
    data=[]
    videos=[]
    events=[]
    links=[]
    for j,(s,d) in enumerate(inputs()):
        t.require(seeds==d["proof"]["seeds"] and d["proof"]["arms"][2]=="N5","Unpaired data")
        multi=candidates(root,proof,j,d)
        tracks=[]
        pred=[]
        ids=[]
        for arm in ARMS:
            r=route(d,multi,arm)
            y=infer(r,nets,m4,heads,phase)
            if arm=="P1":
                t.require(np.array_equal(y,d["pred"][:,2]),"P1 mismatch")
            t.require(not np.any((y>=0)&(r["tid"]<0)),"Future gap fill")
            pred.append(y)
            tracks.append(r["segment"])
            ids.append(r["tid"])
            for start,end,a,b in r["links"]:
                links.append(dict(video=j+1,arm=arm,start=start,end=end,before=a,after=b,gap=end-start-1))
            for seed,row,baseline in zip(seeds,y,pred[0],strict=True):
                meta=dict(video=j+1,arm=arm,seed=seed)
                result=paired(row,baseline,d["y"],d["segment"],r["segment"])
                result.pop("confusion")
                videos.append(dict(**meta,**result))
                for e in boundaries(row,d["pts"],r["segment"],s["events"]):
                    events.append(dict(**meta,**e))
        item=dict(pred=np.stack(pred),track=np.stack(tracks),tid=np.stack(ids),
                  y=d["y"],count=d["count"],segment=d["segment"]+100000*j)
        data.append(item)
        np.savez_compressed(out/f"video{j+1}.npz",**item)
    combined={k:np.concatenate([a[k] for a in data],axis=-1) for k in data[0]}
    stats=[]
    cm={}
    means=[]
    for i,arm in enumerate(ARMS):
        for j,seed in enumerate(seeds):
            r=paired(combined["pred"][i,j],combined["pred"][0,j],combined["y"],
                     combined["segment"],combined["track"][i])
            cm[f"{arm}_{seed}"]=r.pop("confusion")
            stats.append(dict(arm=arm,seed=seed,**r))
        g=[a for a in stats if a["arm"]==arm]
        rise=[e for e in events if e["arm"]==arm and e["old"]==2 and e["target"]==1]
        complete=[e for e in rise if e["complete"]]
        means.append(dict(arm=arm,**{k:float(np.mean([a[k] for a in g])) for k in r},
            rise_covered=len(complete),rise_confirmed=sum(e["confirmed"] for e in complete),
            capped_delay=float(np.mean([e["delay_ms"] for e in rise])),
            covered_delay=float(np.mean([e["delay_ms"] for e in complete])),
            premature=sum(e["prior"]==1 for e in complete),relapse=sum(e["walk_after"] or 0 for e in complete)))
    for name,rows in (("summary",means),("per_seed",stats),("video_metrics",videos),("events",events),("links",links)):
        if rows:
            t.write_rows(out/(name+".csv"),rows)
    t.write_json(out/"confusion.json",cm)
    t.write_json(out/"verification.json",dict(status="PASS",test_used=False,engine=t.REV,arms=ARMS,
        seeds=seeds,reference=t.checksum(root/"verification.json"),matched=combined["pred"][0].size,
        code={k:t.checksum(t.HERE/k) for k in ("p_continuity.py","evaluate_p.py","p_candidates.py","rise_stability.py")},
        files={p.name:t.checksum(p) for p in out.iterdir()}))


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    if len(sys.argv)>2:
        torch.set_num_threads(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            worker(root,Path(sys.argv[2]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=root/datetime.now().strftime("comparison_%Y%m%d_%H%M%S")
        out.mkdir()
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(root),str(out)],t.HERE,timeout=3600)
        t.require((out/"verification.json").exists(),"Missing receipt")
        print("PASS",out)
