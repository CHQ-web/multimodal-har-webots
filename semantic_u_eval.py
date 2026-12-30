"""Train only on SAFER training tracks, freeze T4 and audit three-class decisions."""
import numpy as np
import torch
from evaluate_stability import C,history
from evaluate_m import DATA
from continuous_safer import S
from semantic_t_eval import cohort,weights,predictor,routing,classify,t,rows,MOTION
from semantic_t_policy import infer
from semantic_u_policy import ARMS,features,train,decide
from semantic_three_report import measure
from train_safer_gcn_tcn import write_rows

REFERENCE=t.RESULTS/"semantic_t/full_20261230_034505_000988"
LOCK="653951d5711e41a16c58cfda8ca282dd78cdb03588aa3f283383d29e1f23e12d"


def training():
    proof=t.read(S/"verification.json")
    rc=t.read(t.checked(C/"verification.json",proof["baseline"]))
    fusion=t.read(DATA/"verification.json")
    for p in (proof,rc,fusion):
        t.require(p["status"]=="PASS" and p["engine"]==t.REV and not p["test_used"],"Training source")
    t.checked(C.parent/"receipt.json",rc["training"])
    cases=[r for r in rows(t.checked(C/"selection.csv",rc["files"]["selection.csv"])) if r["status"]=="accepted"]
    with np.load(t.checked(C/"train_rises.npz",rc["files"]["train_rises.npz"])) as d:
        x,m,skip,before=history(C.parent,cases,d["X"],d["motion"])
        y=d["target"]
    t.require(len(cases)==40 and not any(skip) and before.all() and
              all(int(e["row"])==i and int(e["new"])==y[i] and e["bridge"]=="getting_up"
                  for i,e in enumerate(cases)),"Rise alignment")
    manifest=t.read(t.checked(DATA/"windows.json",fusion["manifest"]))
    sha=manifest["splits"]["train"]["sha256"]
    with np.load(t.checked(DATA/"train.npz",sha)) as d:
        use=d["domain"]=="SAFER"
        subjects,idx=np.unique(d["subject"][use],return_inverse=True)
        stable=features(d["X"][use],d["motion"][use])
    t.require(set(e["subject"] for e in cases)<=set(subjects) and not fusion["leakage_checks_failed"],"Leak")
    heads=train(x,m,y,stable,idx)
    info=dict(rise_subjects=len(set(e["subject"] for e in cases)),events=len(y),
              standing=int(y.sum()),stable=len(idx),subjects=len(subjects),stable_sha=sha,
              rise_sha=rc["files"]["train_rises.npz"])
    return heads,set(subjects),info


def motion(box,take):
    center=(box[...,:2]+box[...,2:])/2
    scale=np.array([640.,360.])
    delta=np.diff(center,axis=1,prepend=center[:,:1])/scale
    delta[:,1:][~take[:,:-1]]=0
    b=np.concatenate([delta,(box[...,2:]-box[...,:2])/scale,take[...,None]],axis=2)
    b[~take]=0
    return b.astype(np.float32)


def summarize(out,z,seeds,pred):
    y=z["y"]
    old=pred[0]
    sm,per,detail,cm=[],[],[],{}
    for arm,p in zip(ARMS,pred):
        np.testing.assert_array_equal(p<0,old<0)
        np.testing.assert_array_equal(p[old!=2],old[old!=2])
        for name,mask in dict(All=y>=0,Floors=z["scene"]!="Lobby",Lobby=z["scene"]=="Lobby",
                              F4=z["scene"]=="F4",F8=z["scene"]=="F8").items():
            metrics=[]
            for j,seed in enumerate(seeds):
                m,c=measure(y[mask],p[j,mask],old[j,mask])
                cm[f"{name}_{arm}_{seed}"]=c.tolist()
                metrics.append({k:m[k] for k in ("swaps","swap_rate","walk_stand","stand_walk","walk_recall",
                                "stand_recall","sit_recall","macro_f1","correct_share")})
                per.append(dict(subset=name,arm=arm,seed=seed,**metrics[-1]))
            change=mask&(p!=old)
            sm.append(dict(subset=name,arm=arm,n=mask.sum(),coverage=(p[:,mask]>=0).mean(),
                **{k:np.mean([u[k] for u in metrics]) for k in metrics[0]},
                changed=change.sum(),changed_windows=change.any(0).sum(),corrected=(change&(p==y)).sum(),
                sit_lost=(change&(y==2)).sum(),new_swaps=(change&(y<2)&(p!=y)).sum(),
                false_sit=(mask&(y<2)&(p==2)).sum(),upright_errors=(mask&(y<2)&(p!=y)).sum()))
    for i,v in enumerate(y):
        detail.append(dict(window=z["window_id"][i],scene=z["scene"][i],track=z["track_id"][i],
            frame=z["frame"][i,0],label=v,**{a:" ".join(map(str,p[:,i])) for a,p in zip(ARMS,pred)}))
    for name,data in (("summary",sm),("per_seed",per),("by_window",detail)):
        write_rows(out/(name+".csv"),data)
    t.write_json(out/"confusion.json",cm)
    np.savez_compressed(out/"predictions.npz",pred=pred,arms=ARMS,y=y,seeds=seeds,window=z["window_id"])


def run(out,task):
    ref=t.read(t.checked(REFERENCE/"verification.json",LOCK))
    t.require(ref["status"]=="PASS" and not ref["test_used"] and ref["engine"]==t.REV,"T4 source")
    for name,h in ref["code"].items():
        t.checked(t.HERE/name,h)
    for name,h in ref["files"].items():
        t.checked(REFERENCE/name,h)
    heads,subjects,info=training()
    t.write_json(out/"release.json",heads)
    z,take,a,model,baseline,bank=cohort()
    t.require(baseline==t.read(REFERENCE/"heads.json"),"T4 heads")
    models,*aux=weights()
    t.require(ref["seeds"]==a["seeds"]==[u["training_seed"] for u in models],"Seed drift")
    torch.set_float32_matmul_precision("high")
    nets=[predictor(m) for m in models]
    n5,post,cam,_=classify(z,take,list(routing(z,take)),nets,aux,model,a["laser"])
    audit={}
    raw=infer("T4",bank,n5,post,cam,a["laser"],model["coef"],baseline,audit)
    with np.load(REFERENCE/"predictions.npz") as f:
        np.testing.assert_array_equal(z["window_id"],f["window"])
        np.testing.assert_array_equal(raw,f["pred"][list(f["arms"]).index("T4")])
    b=features(z["X"],motion(z["boxes"],take))
    pred=np.stack([decide(k,raw,n5,audit["sit"],b,heads) for k in ARMS])
    summarize(out,z,a["seeds"],pred)
    code=["semantic_u_policy.py","semantic_u_eval.py","semantic_t_eval.py","semantic_t_policy.py",
          "semantic_r_speed.py","evaluate_stability.py","rise_features.py","standing_replay.py"]
    if task=="full":
        from semantic_u_speed import transitions
        torch.set_float32_matmul_precision("highest")
        transitions(out,MOTION,REFERENCE,baseline,[predictor(m) for m in models],aux,model,heads,subjects)
        code.append("semantic_u_speed.py")
    else:
        from semantic_u_timing import benchmark
        benchmark(out,z,take,a,model,baseline,nets[0],aux,heads)
        code.append("semantic_u_timing.py")
    return code,dict(seeds=a["seeds"],reference=LOCK,training=info,matched=int(raw.size),
                     device=torch.cuda.get_device_name(0))
