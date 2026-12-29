"""SAFER visual transfer and post-switch confirmation delays at 25 Hz."""
import numpy as np
from semantic_r_speed import inputs,windows,forward,S,t,confirm,write_rows
from semantic_s_policy import ARMS,smooth,compensate,gait,evidence,fuse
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


def transitions(out,cache,heads,nets,aux,model):
    proof,ids,events,x,b,skip=inputs()
    with np.load(cache/"safer.npz") as f:
        np.testing.assert_array_equal(f["ids"],ids)
        flow,pts=f["flow"],f["pts"]
    clock=np.arange(69)
    idx=np.arange(38)[:,None]+np.arange(32)
    _,m=windows(x,b,"clean",0)
    signals=flow[:,idx].reshape(-1,32,3)
    stamps=pts[:,idx].reshape(-1,32)
    c=np.cumsum(m[...,:2]*[1280,720],axis=1)
    half=m[...,2:4]*[640,360]
    boxes=np.concatenate([c-half,c+half],axis=-1)
    corrected=[]
    for box,fr,v in zip(boxes,stamps,signals):
        v=v.copy()
        v[0]=0
        corrected.append(compensate(box,fr,v)[0])
    grid=np.broadcast_to(np.arange(32),m.shape[:2])
    data=dict(boxes=np.stack(corrected),frame=grid,rgb_ns=grid*40000000)
    features,g,_=map(np.asarray,zip(*(visual_features(data,i,u) for i,u in enumerate(m[...,4]>0))))
    cam=g*score(features,model["heads"]["visual"]).clip(-3,3)
    rows=[]
    for case in ("clean","pose"):
        z=x.copy()
        if case=="pose":
            z[:,33:41]=0
        a=np.stack([smooth(obs,clock,clock*40000000,mot[:,4]>0) for obs,mot in zip(z,b)])
        np.testing.assert_array_equal(a[...,2:],z[...,2:])
        original,filtered=[forward(u,b,skip,nets,aux,model) for u in (z,a)]
        with np.load(t.checked(S/"labels.npz",proof["files"]["labels.npz"])) as f:
            expected=f["event_clean_0" if case=="clean" else "event_pose_8"][-1][:,ids,:]
        np.testing.assert_array_equal(original[0].reshape(expected.shape),expected)
        xx,_=windows(z,b,"clean",0)
        feat=np.stack([gait(p,fr,np.rint(fr*1e6).astype(np.int64),v[:,4]>0)
                       for p,fr,v in zip(xx,stamps,m)])
        swing=evidence(feat,heads["gait"])
        zero=np.zeros(len(cam))
        for arm in ARMS:
            p,_=fuse(arm,original[:2],filtered[:2],original[2],zero,zero,cam,swing,
                     np.full_like(zero,np.nan),model["coef"])
            p=p.reshape(expected.shape)
            if arm=="S0":
                ref=p
            if arm=="S4":
                np.testing.assert_array_equal(p,ref)
            for seed,seq in zip(proof["seeds"],p):
                for e,trace in zip(events,seq):
                    k=confirm(trace[6:],e["new"],32)
                    rows.append(dict(case=case,arm=arm,event=e["event"],action=e["action"],
                        seed=seed,ms=40*k,early=int(trace[5]==e["new"]),
                        trace=" ".join(map(str,trace[6:]))))
    write_rows(out/"transition_details.csv",rows)
    write_rows(out/"transitions.csv",list(summary(rows)))
