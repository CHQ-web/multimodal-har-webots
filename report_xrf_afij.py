"""Rebuild the four frozen classifiers on CPU, then count paired changes."""
from pathlib import Path
import sys
import numpy as np
import torch
from evaluate_xrf_afij import ARMS, KEYS, PRIOR, rates
from evaluate_xrf_sitting import (CLASSES, REV, SOURCE_SHA, checked, checksum, cohort, protect,
                                  read, require, table, write_json)
from masked_gcn_tcn import ReferenceGCNTCN
from ost_fusion_i.model import Gated
from ost_fusion_j.model import Memory


def changes(before, after, group):
    require(len(before)>0 and before.shape==after.shape==group.shape, "Unpaired rows")
    a,b=before==2,after==2
    diff=np.array([int(b[group==s].sum())-int(a[group==s].sum()) for s in np.unique(group)])
    return dict(n=len(a),lost=int((a&~b).sum()),corrected=int((~a&b).sum()),
                correct_both=int((a&b).sum()),wrong_both=int((~a&~b).sum()),
                delta_pp=100*int(diff.sum())/len(a),subjects_lower=int((diff<0).sum()),
                subjects_tied=int((diff==0).sum()),subjects_higher=int((diff>0).sum()))


@torch.inference_mode()
def report(out):
    torch.set_num_threads(1)
    proof=read(out/"verification.json")
    require(proof["engine"]==REV and proof["status"]=="PASS" and not proof["test_used"],"Replay")
    for f,h in proof["sha"].items():
        checked(out/f,h)
    plan=read(out/"plan.json")
    for f,h in plan["snapshot"].items():
        checked(out/"snapshot"/f,h)
    previous=read(checked(PRIOR/"pass1.json",plan["prior"]))
    cfg=read(out/"snapshot/config.json")
    protect(cfg)
    data=cohort()
    raw=read(out/"pass1.json")
    require(raw==read(out/"pass2.json") and raw["input_sha"]==previous["input_sha"]==cfg["feature_sha"]
            and plan["source_sha"]==SOURCE_SHA,"Replay inputs")
    x,m=[torch.from_numpy(data[k]) for k in ("X","motion")]
    subjects=data["group"]
    preds={}
    for arm,key in zip(ARMS,KEYS,strict=True):
        c=cfg["models"][key]
        require(c["group"]==arm and c["training_seed"]==2026,"Group")
        def load(k):
            return torch.load(c[k],weights_only=True,map_location="cpu")
        net=ReferenceGCNTCN()
        net.load_state_dict(load("weights")["state_dict"])
        if arm=="I":
            net=Gated(net)
            net.gate.load_state_dict(load("gate")["gate"])
        if arm=="J3":
            net=Memory(net,load("gate")["gate"],arm)
            net.restore(load("adapter"))
        z=net.eval()(x,m).numpy()
        result=raw["outputs"][key]
        if arm in ("A","J3"):
            require(result==previous["outputs"][key],"Prior logits")
        require(z.argmax(1).tolist()==result["pred"],"CPU "+arm)
        np.testing.assert_allclose(z,np.array(result["logits"]),atol=1e-4,rtol=1e-4)
        preds[arm]=z.argmax(1)
    seen=data["X"][...,3]>.5
    held=(np.logical_or.accumulate(seen,axis=1)&~seen).any((1,2))
    sets={"all":np.ones(len(held),bool),"no_held_joint":~held,"held_joint":held}
    sets.update({str(s):subjects==s for s in np.unique(subjects)})
    metrics=[];pairs=[]
    for scope,ix in sets.items():
        if not ix.any():continue
        for arm,p in preds.items():
            metrics.append(dict(scope=scope,model=arm,**rates(p[ix])))
        for u,v in zip(ARMS,ARMS[1:]):
            pairs.append(dict(scope=scope,before=u,after=v,**changes(preds[u][ix],preds[v][ix],subjects[ix])))
    rows=[dict(window_id=w,subject=subjects[i],truth="Sitting",held=int(held[i]),
               **{k:CLASSES[p[i]] for k,p in preds.items()}) for i,w in enumerate(data["window_id"])]
    files={"metrics.csv":metrics,"paired.csv":pairs,"predictions.csv":rows}
    for name,items in files.items():
        table(out/name,items,list(items[0]))
    write_json(out/"report_receipt.json",dict(status="PASS",cpu_labels=len(rows)*len(preds),
               source=checksum(out/"verification.json"),script=checksum(Path(__file__)),
               files={k:checksum(out/k) for k in files}))
    print("CPU PASS",len(rows)*len(preds),pairs[:3])


if __name__=="__main__":
    report(Path(sys.argv[1]))
