"""Paired tracking and activity replay. Freeze raw posture, camera and LiDAR evidence."""
import numpy as np
import torch
from semantic_t_eval import cohort,weights,predictor,routing,classify,t,MOTION
from semantic_t_policy import infer
from semantic_u_eval import motion,training
from semantic_v_policy import prepare,policy
from semantic_w_policy import ARMS,filter_motion,complete
from semantic_three_report import measure
from train_safer_gcn_tcn import write_rows
from standing_replay import windows,predict,score,phase_features,run as vote

REFERENCE=t.RESULTS/"semantic_v/full_20261230_142628_210962"
LOCK="e7bd179bb0f3faba872c4736f79ec1423be95b1c92585f85ebd355f69e021011"


def finish(arm,x,m,flags,base,post,cam,laser,model,baseline,bank,heads):
    audit={}
    raw=infer("T4",bank,base,post,cam,laser,model["coef"],baseline,audit)
    b=prepare(x,m,heads)
    p=policy("V5",raw,base,audit["sit"],b,heads)
    b["direct"]=score(b["direction"],heads["direction"])
    final=complete(arm,p,b,flags,audit)
    return final,p


@torch.no_grad()
def track_forward(arm,X, boxes, routes, predictors, heads):
    # Hold selection, track segments and gaps fixed. Use original rolling 32-step history.
    m4,aux,phase = heads
    pieces = []
    for ids,r in routes:
        observed = r["tid"]>=0
        a = X[ids].reshape(-1,17,4).copy()
        b = boxes[ids].reshape(-1,4)*2
        a[~observed] = 0
        b[~observed] = 0
        ends,u,v = windows(dict(r,x=a,box=b))
        if len(ends):
            pieces.append((ids,ends,u,v,r["segment"][ends]))
    z = np.concatenate([a[2] for a in pieces])
    b = np.concatenate([a[3] for a in pieces])
    b,_=filter_motion(arm,z,b)
    u,v = torch.from_numpy(z).cuda(),torch.from_numpy(b).cuda()
    v[...,2:4] = 0
    logits = np.stack([net(u,v) for net in predictors])
    raw,diag = predict(z,b,logits,m4,aux)
    h = score(phase_features(z,b),phase)
    if not np.isfinite(logits).all() or not np.isfinite(h).all():
        raise ValueError("Invalid forward pass")
    offset = 0
    outputs = np.full((len(predictors),len(X)),-1,int)
    for ids,ends,_,_,segments in pieces:
        for ix in np.split(np.arange(len(ends)),np.flatnonzero(np.diff(segments))+1):
            loc = ix+offset
            final = ends[ix]%32==31
            for j in range(len(predictors)):
                p = vote(raw[1,j,loc],raw[2,j,loc],diag[:,loc].T,h[loc],"N5")
                outputs[j,ids[ends[ix][final]//32]] = p[final]
        offset += len(ends)
    return outputs


def summarize(out,z,seeds,pred):
    y=z["y"]
    old=pred[0]
    sm,per,detail,cm=[],[],[],{}
    for arm,p in zip(ARMS,pred):
        np.testing.assert_array_equal(p<0,old<0)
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
                sit_lost=(change&(y==2)&(old==2)).sum(),new_swaps=(change&(y<2)&(p>=0)&(p<2)&(p!=y)).sum(),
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
    t.require(ref["status"]=="PASS" and not ref["test_used"] and ref["engine"]==t.REV,"V source")
    for name,h in ref["code"].items():
        t.checked(t.HERE/name,h)
    for name,h in ref["files"].items():
        t.checked(REFERENCE/name,h)
    heads=t.read(REFERENCE/"release.json")
    original,subjects,info=training()
    t.require(all(heads[n]==v for n,v in original.items()) and info==ref["training"],"Frozen heads")
    z,take,a,model,baseline,bank=cohort()
    models,*aux=weights()
    t.require(ref["seeds"]==a["seeds"]==[u["training_seed"] for u in models],"Seed drift")
    torch.set_float32_matmul_precision("high")
    nets=[predictor(m) for m in models]
    routes=list(routing(z,take))
    n5,post,cam,_=classify(z,take,routes,nets,aux,model,a["laser"])
    decisions=[]
    diagnostics=[]
    for arm in ARMS:
        base=track_forward(arm,z["X"],z["boxes"],routes,nets,aux)
        if arm=="W0":
            np.testing.assert_array_equal(base,n5)
        m,flags=filter_motion(arm,z["X"],motion(z["boxes"],take))
        p,pre=finish(arm,z["X"],m,flags,base,post,cam,a["laser"],model,baseline,bank,heads)
        decisions.append(p)
        diagnostics.append(dict(arm=arm,**{k:int((v>0).sum()) for k,v in flags.items()},
                                overrides=int((p!=pre).sum())))
    pred=np.stack(decisions)
    with np.load(REFERENCE/"predictions.npz") as f:
        np.testing.assert_array_equal(z["window_id"],f["window"])
        np.testing.assert_array_equal(pred[0],f["pred"][list(f["arms"]).index("V5")])
    summarize(out,z,a["seeds"],pred)
    write_rows(out/"semantic_flags.csv",diagnostics)
    print("PASS Semantic2D",pred.shape,flush=True)
    from semantic_w_speed import transitions
    torch.set_float32_matmul_precision("highest")
    transitions(out,MOTION,REFERENCE,baseline,[predictor(m) for m in models],aux,model,heads,subjects)
    code=["semantic_w_policy.py","semantic_w_eval.py","semantic_w_speed.py","p_continuity.py",
          "rise_stability.py","m_features.py","semantic_s_policy.py","semantic_fusion_heads.py",
          "continuous_safer.py","semantic_three_way.py","transition_metrics.py",*ref["code"]]
    return code,dict(seeds=a["seeds"],reference=LOCK,training=info,matched=int(pred[0].size),
                     device=torch.cuda.get_device_name(0))
