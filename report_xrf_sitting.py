"""Check Open-ScientistTwo outputs with the CPU training classes and score paired predictions."""
from pathlib import Path
import sys
import numpy as np
from evaluate_xrf_sitting import (A, J, REV, CLASSES, SEEDS, SOURCE_SHA, checked, checksum,
                                  cohort, protect, read, require, table, write_json)


def verify(out,d):
    proof = read(out/"verification.json")
    require(proof["status"]=="PASS" and proof["engine"]==REV and proof["passes"]==2
            and not proof["test_used"], "No double replay")
    for name,h in proof["sha"].items():
        checked(out/name,h)
    plan = read(out/"plan.json")
    for name,h in plan["snapshot"].items():
        checked(out/"snapshot"/name,h)
    cfg = read(out/"snapshot/config.json")
    protect(cfg)
    result = read(out/"pass1.json")
    require(result==read(out/"pass2.json") and result["input_sha"]==cfg["feature_sha"]
            and plan["source_sha"]==cfg["source_sha"]==SOURCE_SHA and plan["primary"]==[A,J]
            and list(result["outputs"])==[A]+[f"J3_{s}" for s in SEEDS], "Changed experiment")
    with np.load(cfg["features"],allow_pickle=False) as src:
        for name in ("X","motion"):
            require(np.array_equal(src[name],d[name]),"Feature mismatch")
    import torch
    from masked_gcn_tcn import ReferenceGCNTCN
    from ost_fusion_j.model import Memory

    torch.set_num_threads(1)
    x,m = [torch.from_numpy(d[k]) for k in ("X","motion")]
    errors = {}
    with torch.inference_mode():
        for name,c in cfg["models"].items():
            def load(key):
                return torch.load(c[key],map_location="cpu",weights_only=True)
            net = ReferenceGCNTCN()
            net.load_state_dict(load("weights")["state_dict"],strict=True)
            if name!=A:
                net = Memory(net,load("gate")["gate"],"J3")
                net.restore(load("adapter"))
            cpu = net.eval()(x,m).numpy()
            raw = result["outputs"][name]
            require(cpu.argmax(1).tolist()==raw["pred"], "CPU label mismatch "+name)
            errors[name]=float(np.abs(cpu-np.asarray(raw["logits"])).max())
    print("CPU matches all labels",errors,flush=True)
    return {key:np.array(val["pred"]) for key,val in result["outputs"].items()}, errors


def rates(pred):
    require(pred.ndim==1 and len(pred) and np.isin(pred,[0,1,2]).all(),"Invalid predictions")
    w,t,s = map(int,np.bincount(pred,minlength=3))
    return dict(n=len(pred),sitting=s,standing=t,walking=w,
                sitting_pct=100*s/len(pred),standing_pct=100*t/len(pred),walking_pct=100*w/len(pred))


def paired(a,j,group):
    require(a.shape==j.shape==group.shape,"Non-paired data")
    sub = np.unique(group)
    parts = [group==s for s in sub]
    rows = []
    for s,ix in zip(sub,parts):
        r = dict(subject=str(s),n=int(ix.sum()))
        for key,z in [("GCN",a),("J3",j)]:
            r.update({key+"_"+k:v for k,v in rates(z[ix]).items() if k!="n"})
        rows.append(r)
    # Resample whole subjects jointly. Each draw retains that person's entire set of takes.
    rng = np.random.default_rng(2026)
    draws = rng.integers(0,len(sub),size=(20000,len(sub)))
    n = np.array([r["n"] for r in rows])
    metrics = {}
    for cls,key in ((2,"sitting"),(1,"standing")):
        delta = np.array([r["J3_"+key]-r["GCN_"+key] for r in rows])
        boot = 100*delta[draws].sum(1)/n[draws].sum(1)
        metrics[key]=dict(j3_minus_gcn_pp=100*int(delta.sum())/len(a),
                          paired_subject_bootstrap95_pp=np.percentile(boot,[2.5,97.5]).tolist(),
                          equal_subject_gcn_pct=float(np.mean([r["GCN_"+key+"_pct"] for r in rows])),
                          equal_subject_j3_pct=float(np.mean([r["J3_"+key+"_pct"] for r in rows])),
                          j3_higher=int((delta>0).sum()),same=int((delta==0).sum()),j3_lower=int((delta<0).sum()))
    metrics["paired_table_gcn_rows_j3_columns"]=np.bincount(3*a+j,minlength=9).reshape(3,3).tolist()
    return rows,metrics


def report(out):
    d = cohort()
    preds,errors = verify(out,d)
    a,j = preds[A],preds[J]
    by_subject,stats = paired(a,j,d["group"])
    summary = [dict(model=k,**rates(z)) for k,z in preds.items()]
    # Diagnostic only. A held joint must have a prior observation inside the same window.
    seen = d["X"][...,3]>.5
    held = np.logical_or.accumulate(seen,axis=1) & ~seen
    has_memory = held.any((1,2))
    stats["held_positions_by_joint"]=held.sum((0,1)).tolist()
    stats["no_held_joint"]={key:rates(z[~has_memory]) for key,z in [(A,a),(J,j)]} if (~has_memory).any() else {}
    records=[]
    for i,key in enumerate(d["window_id"]):
        rec=dict(window_id=key,subject=d["group"][i],truth="Sitting",
                 held_joint_steps=int(held[i].sum()),disagree=int(a[i]!=j[i]))
        rec.update({k:CLASSES[z[i]] for k,z in preds.items()})
        records.append(rec)
    for file,rows in [("metrics.csv",summary),("per_subject.csv",by_subject),("predictions.csv",records)]:
        table(out/file,rows,list(rows[0]))
    stats.update(scores=summary,classes=list(CLASSES),cpu_max_logit_difference=errors,
                 subjects=len(by_subject),bootstrap_draws=20000,bootstrap_seed=2026)
    write_json(out/"paired.json",stats)
    write_json(out/"report_receipt.json",dict(status="PASS",checks="CPU labels and 2 OST passes",
               sha={k:checksum(out/k) for k in ["verification.json","metrics.csv","per_subject.csv",
                    "predictions.csv","paired.json"]},script=checksum(Path(__file__))))
    print(stats["sitting"],stats["standing"],stats["no_held_joint"])


if __name__=="__main__":
    report(Path(sys.argv[1]))
