"""SAFER 25 Hz transfer control. No laser or crop metadata invented."""
from pathlib import Path
import numpy as np
import torch
from continuous_safer import S
from evaluate_stability import C,M,T,history,windows,extend,t,predict
from rise_features import score
from semantic_three_way import posture
from semantic_fusion_heads import visual_features
from semantic_r_policy import ARMS,MEMORY,risk_sequence,fuse
from transition_metrics import confirm
from train_safer_gcn_tcn import write_rows


def inputs():
    proof=t.read(S/"verification.json")
    ref=t.read(t.checked(C/"verification.json",proof["baseline"]))
    old=t.read(t.checked(M/"verification.json",ref["baseline"]))
    events=t.read(t.checked(T/"events.json",old["events"]))
    rec=t.read(T/"verification.json")
    cfg=t.read(t.checked(T/"snapshot/config.json",rec["snapshot"]["config.json"]))
    with np.load(t.checked(cfg["input"],cfg["sha"])) as f:
        x,b,skip,_=history(Path(cfg["input"]).parent.parent,events,f["X"],f["motion"])
    ids=[i for i,e in enumerate(events) if e["kind"]=="switch"]
    t.require(len(ids)==57 and all(events[i]["domain"]=="SAFER" for i in ids),"Switch cohort")
    return proof,ids,[events[i] for i in ids],x[ids],b[ids],np.asarray(skip)[ids]


def forward(x,b,skip,nets,aux,model):
    z,m=windows(x,b,"clean",0)
    u,v=torch.from_numpy(z).cuda(),torch.from_numpy(m).cuda()
    v[...,2:4]=0
    logits=np.stack([net(u,v) for net in nets])
    raw,sig=predict(z,m,logits,*aux[:2])
    pred,_=extend(raw,sig,z,m,dict(head=aux[2]),38,skip)
    # Foot position up to translation, reconstructed from normalized centre increments.
    c=np.cumsum(m[...,:2]*[1280,720],axis=1)
    half=m[...,2:4]*[640,360]
    valid=m[...,4]>0
    frame=np.broadcast_to(np.arange(32),valid.shape)
    data=dict(boxes=np.concatenate([c-half,c+half],axis=-1),frame=frame,rgb_ns=frame*40000000)
    geo,q=map(np.asarray,zip(*(posture(a,s,f) for a,s,f in zip(z,valid,frame))))
    motion,g,_=map(np.asarray,zip(*(visual_features(data,i,s) for i,s in enumerate(valid))))
    post=q*score(geo,model["heads"]["pose"]).clip(-3,3)
    cam=g*score(motion,model["heads"]["visual"]).clip(-3,3)
    return pred[-1].astype(int),post,cam


def transitions(out,heads,nets,aux,model):
    proof,ids,events,x,b,skip=inputs()
    rows,summary=[],[]
    clock=np.arange(69)
    for kind,n in (("clean",0),("pose",8)):
        z=x.copy()
        if n:
            z[:,33:41]=0
        c,r,held,_=map(np.asarray,zip(*(risk_sequence(a,clock,clock*40000000,
            -np.ones(69),m[:,4]>0,heads["Lobby"]) for a,m in zip(z,b))))
        original,memory=[forward(a,b,skip,nets,aux,model) for a in (z,held)]
        with np.load(t.checked(S/"labels.npz",proof["files"]["labels.npz"])) as f:
            expected=f[f"event_{kind}_{n}"][-1][:,ids,:]
        np.testing.assert_array_equal(original[0].reshape(expected.shape),expected)
        zero=np.zeros_like(original[1])
        missing=np.full_like(zero,np.nan)
        outputs={}
        for arm in ARMS:
            v=memory if arm in MEMORY else original
            p=fuse(arm,*v,zero,model["coef"],c[:,31:].ravel(),r[:,31:].ravel(),missing,missing)
            outputs[arm]=p.reshape(expected.shape)
            for seed,seq in zip(proof["seeds"],outputs[arm]):
                for e,trace in zip(events,seq):
                    k=confirm(trace[6:],e["new"],32)
                    rows.append(dict(case=kind,arm=arm,event=e["event"],action=e["action"],
                        seed=seed,confirmed=int(k<32),capped_ms=40*k,
                        initial_correct=int(trace[6]==e["new"]),trace=" ".join(map(str,trace[6:]))))
            for action in ["all","walk_stand"]+sorted(set(e["action"] for e in events)):
                sel=[a for a in rows if a["case"]==kind and a["arm"]==arm and
                    (action=="all" or a["action"]==action or (action=="walk_stand" and
                    a["action"] in ("Walking->Standing","Standing->Walking")))]
                delays=[a["capped_ms"] for a in sel]
                summary.append(dict(case=kind,arm=arm,action=action,events=len(sel)//len(nets),
                    trials=len(sel),miss=sum(1-a["confirmed"] for a in sel),
                    mean_ms=np.mean(delays),median_ms=np.median(delays),p95_ms=np.percentile(delays,95)))
        for i,j in (("R2","R4"),("R3","R5")):
            np.testing.assert_array_equal(outputs[i],outputs[j])
    write_rows(out/"transition_details.csv",rows)
    write_rows(out/"transitions.csv",summary)
