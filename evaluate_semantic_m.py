"""Open-ScientistTwo worker for the P4-based M1-M6 development comparison."""
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from semantic_p4 import dataset,prepare,visual,t,REVIEW
from semantic_fusion_heads import evidence,fuse,ARMS

REFERENCE=(0,0,0,0,0,1)
SOURCE=(None,None,"L8","L8w","L11w","L11w")


def metrics(y,p,ref):
    keep=p>=0
    cm=np.bincount(3*y[keep].astype(int)+p[keep],minlength=9).reshape(3,3)
    pop=np.bincount(y.astype(int),minlength=3)
    def rate(a,b):
        return float(a/b) if b else None
    ws=(y<2)
    fixed=(ref!=y)&(p==y)&ws
    broken=(ref==y)&(p!=y)&ws
    return dict(n=len(y),covered=int(sum(keep)),walking=int(pop[0]),standing=int(pop[1]),sitting=int(pop[2]),
                stand_recall=rate(cm[1,1],pop[1]),walk_recall=rate(cm[0,0],pop[0]),
                stand_walk=rate(cm[1,0],pop[1]),walk_stand=rate(cm[0,1],pop[0]),
                stand_sit=rate(cm[1,2],pop[1]),stand_missing=int(pop[1]-cm[1].sum()),
                swaps=int(cm[1,0]+cm[0,1]),swap_rate=rate(cm[1,0]+cm[0,1],pop[0]+pop[1]),
                balanced_swap=(float(cm[1,0]/pop[1]+cm[0,1]/pop[0])/2 if min(pop[:2]) else None),
                correct_share=rate(cm.trace(),len(y)),accuracy=rate(cm.trace(),keep.sum()),
                changed=int((p!=ref).sum()),fixed=int(fixed.sum()),broken=int(broken.sum())),cm


def report(out,d,seeds,pred,counts):
    y=d["y"]
    val=d["split"]=="validation"
    floor=d["split"]=="floor_reviewed"
    supported=(counts["L8"][0]>0)&(counts["L11w"][0]>0)
    subsets={"Lobby":val,"F4":d["scene"]=="F4","F8":d["scene"]=="F8","Floors":floor}
    for key,mask in (("Lobby",val),("Floors",floor)):
        subsets[key+"_paired"]=mask&d["paired"]
        subsets[key+"_supported"]=mask&supported
    per_seed=[]
    overall=[]
    cms={}
    for key,mask in subsets.items():
        for a,arm in enumerate(ARMS):
            source=SOURCE[a]
            meta=dict(subset=key,arm=arm,reference=ARMS[REFERENCE[a]],
                      active=int((mask&(counts[source][0]>0)&(pred[0,0]>=0)).sum()) if source else 0)
            results=[]
            for j,seed in enumerate(seeds):
                r,cm=metrics(y[mask],pred[a,j,mask],pred[REFERENCE[a],j,mask])
                per_seed.append(dict(**meta,seed=seed,**r))
                results.append(r)
                cms[f"{key}_{arm}_{seed}"]=cm.tolist()
            overall.append(dict(**meta,**{k:float(np.mean([r[k] for r in results])) if results[0][k] is not None else None for k in results[0]}))
    t.write_rows(out/"summary.csv",overall)
    t.write_rows(out/"per_seed.csv",per_seed)
    t.write_json(out/"confusion.json",cms)


@torch.no_grad()
def worker(out):
    d=dataset()
    rivals,world,stamp,good,odom=prepare(d)
    seeds,base,accepted=visual(d,rivals)
    scores,counts,heads=evidence(d,accepted,world,stamp,good,base[0]>=0)
    pred=fuse(base,scores)
    t.require(np.array_equal(base,pred[0]) and np.all((pred==2)==(base==2))
              and np.all((pred<0)==(base<0)),"Visual policy drift")
    for i,key in enumerate(SOURCE):
        if key:
            missing=counts[key][0]==0
            t.require(np.array_equal(pred[i][:,missing],pred[REFERENCE[i]][:,missing]),"Fallback failed")
    t.write_json(out/"heads.json",heads)
    np.savez_compressed(out/"predictions.npz",pred=pred,accepted=accepted,**{k:d[k] for k in
        ("window_id","track_id","scene","split","y","paired")},**scores,
        **{k+"_gain":v[0] for k,v in counts.items()},**{k+"_scans":v[1] for k,v in counts.items()})
    report(out,d,seeds,pred,counts)
    t.write_json(out/"verification.json",dict(status="PASS",engine=t.REV,test_used=False,
        seeds=seeds,arms=ARMS,odom=odom,audit=t.checksum(REVIEW/"audit.json"),
        code={f:t.checksum(t.HERE/f) for f in ("evaluate_semantic_m.py","semantic_p4.py",
             "semantic_fusion_heads.py","p_continuity.py","continuous_safer.py","rise_stability.py","rise_features.py")},
        files={p.name:t.checksum(p) for p in out.iterdir()}))


if __name__=="__main__":
    if len(sys.argv)>1:
        torch.set_num_threads(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            worker(Path(sys.argv[1]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=t.RESULTS/"semantic_p4_m"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
        out.mkdir(parents=True)
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(out)],t.HERE,timeout=3600)
        t.require((out/"verification.json").exists(),"Incomplete replay")
        print("PASS",out)
