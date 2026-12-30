"""V-series paired replay against a locked U2 reference."""
import numpy as np
import torch
from semantic_t_eval import cohort,weights,predictor,routing,classify,t,MOTION
from semantic_t_policy import infer
from semantic_u_eval import training,REFERENCE as T4,motion
from semantic_v_policy import ARMS,prepare,policy,train_direction
from semantic_three_report import measure
from train_safer_gcn_tcn import write_rows

REFERENCE=t.RESULTS/"semantic_u/full_20261230_141440_025670"
LOCK="91421674e9c197c85b791ad675a4951555654a1d2b79a286d308b94869b92f60"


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
    t.require(ref["status"]=="PASS" and not ref["test_used"] and ref["engine"]==t.REV,"U2 source")
    for name,h in ref["code"].items():
        t.checked(t.HERE/name,h)
    for name,h in ref["files"].items():
        t.checked(REFERENCE/name,h)
    heads,subjects,info=training()
    t.require(heads==t.read(REFERENCE/"release.json"),"Frozen U2 heads")
    heads["legs"]=train_direction()
    t.write_json(out/"release.json",heads)
    z,take,a,model,baseline,bank=cohort()
    t.require(baseline==t.read(T4/"heads.json"),"T4 heads")
    models,*aux=weights()
    t.require(ref["seeds"]==a["seeds"]==[u["training_seed"] for u in models],"Seed drift")
    torch.set_float32_matmul_precision("high")
    nets=[predictor(m) for m in models]
    n5,post,cam,_=classify(z,take,list(routing(z,take)),nets,aux,model,a["laser"])
    audit={}
    raw=infer("T4",bank,n5,post,cam,a["laser"],model["coef"],baseline,audit)
    with np.load(REFERENCE/"predictions.npz") as f:
        np.testing.assert_array_equal(z["window_id"],f["window"])
        np.testing.assert_array_equal(raw,f["pred"][list(f["arms"]).index("U0")])
        prior=f["pred"][list(f["arms"]).index("U2")]
        np.testing.assert_array_equal(raw,prior)
    b=prepare(z["X"],motion(z["boxes"],take),heads)
    pred=np.stack([policy(k,raw,n5,audit["sit"],b,heads) for k in ARMS])
    np.testing.assert_array_equal(pred[0],prior)
    summarize(out,z,a["seeds"],pred)
    code=["semantic_v_policy.py","semantic_v_eval.py","semantic_u_policy.py","semantic_u_eval.py","semantic_t_eval.py","semantic_t_policy.py",
          "semantic_r_speed.py","evaluate_stability.py","rise_features.py","standing_replay.py"]
    if task=="full":
        from semantic_v_speed import transitions
        torch.set_float32_matmul_precision("highest")
        transitions(out,MOTION,REFERENCE,baseline,[predictor(m) for m in models],aux,model,heads,subjects)
        code.append("semantic_v_speed.py")
    else:
        from semantic_v_timing import benchmark
        benchmark(out,z,take,a,model,baseline,nets[0],aux,heads)
        code.append("semantic_v_timing.py")
    return code,dict(seeds=a["seeds"],reference=LOCK,training=info,matched=int(raw.size),
                     device=torch.cuda.get_device_name(0))
