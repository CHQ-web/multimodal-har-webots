"""Single-window post-extraction replay, timed separately from accuracy."""
from time import perf_counter_ns
import numpy as np
import torch
from standing_replay import forward,routing
from semantic_three_way import posture
from semantic_fusion_heads import visual_features
from rise_features import score
from semantic_r_policy import ARMS,MEMORY,risk_sequence,fuse
from train_safer_gcn_tcn import write_rows


def benchmark(out,z,accepted,heads,a,model,net,aux):
    # Slice actual frozen routes, using one prediction at the end of an isolated window.
    trials=[]
    for ids,route in routing(z,accepted):
        for j,i in enumerate(ids):
            if z["scene"][i]=="Lobby" or a["old"][0,i]<0:
                continue
            part={k:z[k][i:i+1] for k in ("X","frame","rgb_ns","boxes")}
            r={k:route[k][32*j:32*j+32] for k in ("segment","tid")}
            trials.append((i,part,[(np.array([0]),r)]))
    if len(trials)!=118:
        raise ValueError("Timing cohort")

    def one(arm,i,d,routes):
        take=accepted[i]
        x,f=d["X"][0],d["frame"][0]
        cur=risk=np.zeros(1)
        if arm=="R1":
            cur=1-x[-1,:,2].astype(float).mean(keepdims=True)
        elif arm!="R0":
            c,h,x,_=risk_sequence(x,f,d["rgb_ns"][0],a["crop"][i],take,
                heads[z["scene"][i]],arm in MEMORY)
            cur,risk=c[-1:],h[-1:]
        base=forward(x[None],d["boxes"],routes,[net],aux)
        geo,q=posture(x,take,f)
        motion,g,_=visual_features(d,0,take)
        post=q*score(geo[None],model["heads"]["pose"]).clip(-3,3)
        cam=g*score(motion[None],model["heads"]["visual"]).clip(-3,3)
        return fuse(arm,base,post,cam,a["laser"][i:i+1],model["coef"],cur,risk,
                    a["q1"][i:i+1],a["q2"][i:i+1])

    for item in trials[:5]:
        for arm in ARMS:
            one(arm,*item)
    rows=[]
    rng=np.random.default_rng(614)
    for rep in range(3):
        for k in rng.permutation(len(trials)):
            item=trials[k]
            for arm in rng.permutation(ARMS).tolist():
                torch.cuda.synchronize()
                start=perf_counter_ns()
                pred=one(arm,*item)
                torch.cuda.synchronize()
                ms=(perf_counter_ns()-start)/1e6
                if pred[0,0]<0:
                    raise ValueError("Missing decision")
                rows.append(dict(arm=arm,rep=rep,window=z["window_id"][item[0]],ms=ms))
    stats=[]
    for arm in ARMS:
        a_ms=np.array([r["ms"] for r in rows if r["arm"]==arm])
        stats.append(dict(arm=arm,n=len(a_ms),median_ms=np.median(a_ms),
                          p95_ms=np.percentile(a_ms,95),mean_ms=a_ms.mean()))
    write_rows(out/"timing_samples.csv",rows)
    write_rows(out/"timing.csv",stats)
