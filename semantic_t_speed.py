"""SAFER visual transfer and post-switch confirmation delays at 25 Hz."""
import numpy as np
from semantic_r_speed import inputs,windows,forward,S,t,confirm,write_rows
from semantic_t_policy import ARMS as MAIN,CONTROL,pose_bank,infer
from diagnose_semantic_walk import rows as csv_rows
ARMS=MAIN+(CONTROL,)
from rise_features import score
from semantic_fusion_heads import visual_features


def summary(rows):
    actions=sorted(set(r["action"] for r in rows))
    for case in ("clean","pose"):
        for arm in ARMS:
            subset=[r for r in rows if r["case"]==case and r["arm"]==arm]
            for action in ["all","walk_stand"]+actions:
                chosen=[r for r in subset if action=="all" or r["action"]==action or
                    (action=="walk_stand" and r["action"] in ("Walking->Standing","Standing->Walking"))]
                v=[r["ms"] for r in chosen]
                yield dict(case=case,arm=arm,action=action,events=len(set(r["event"] for r in chosen)),
                    trials=len(v),miss=v.count(1280),mean_ms=np.mean(v),median_ms=np.median(v),
                    p95_ms=np.percentile(v,95),early=sum(r["early"] for r in chosen))


def transitions(out,cache,source,heads,nets,aux,model):
    proof,ids,events,x,b,skip=inputs()
    with np.load(cache/"safer.npz") as f:
        np.testing.assert_array_equal(f["ids"],ids)
        flow,pts=f["flow"],f["pts"]
    idx=np.arange(38)[:,None]+np.arange(32)
    _,m=windows(x,b,"clean",0)
    stamps=pts[:,idx].reshape(-1,32)
    refs={(r["case"],r["arm"],int(r["seed"]),int(r["event"])):r["trace"]
          for r in csv_rows(source/"transition_details.csv") if r["arm"] in ("S0","S3")}
    rows=[]
    for case in ("clean","pose"):
        z=x.copy()
        if case=="pose":
            z[:,33:41]=0
        original=forward(z,b,skip,nets,aux,model)
        with np.load(t.checked(S/"labels.npz",proof["files"]["labels.npz"])) as f:
            expected=f["event_clean_0" if case=="clean" else "event_pose_8"][-1][:,ids,:]
        np.testing.assert_array_equal(original[0].reshape(expected.shape),expected)
        xx,_=windows(z,b,"clean",0)
        bank=pose_bank(xx,stamps,np.rint(stamps*1e6).astype(np.int64),m[...,4]>0)
        zero=np.zeros(len(xx))
        for arm in ARMS:
            p=infer(arm,bank,*original,zero,model["coef"],heads).reshape(expected.shape)
            if arm=="T4":
                ref=p
            if arm=="T5":
                np.testing.assert_array_equal(p,ref)
            for seed,seq in zip(proof["seeds"],p):
                for e,trace in zip(events,seq):
                    if arm in ("T0","T1"):
                        key=(case,("S0" if arm=="T0" else "S3"),seed,e["event"])
                        t.require(refs[key]==" ".join(map(str,trace[6:])),"SAFER reference")
                    k=confirm(trace[6:],e["new"],32)
                    rows.append(dict(case=case,arm=arm,event=e["event"],action=e["action"],
                        seed=seed,ms=40*k,early=int(trace[5]==e["new"]),
                        trace=" ".join(map(str,trace[6:]))))
    write_rows(out/"transition_details.csv",rows)
    write_rows(out/"transitions.csv",list(summary(rows)))
