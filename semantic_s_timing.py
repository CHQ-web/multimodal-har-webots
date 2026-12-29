"""Single-window timing with precomputed optical flow and registered L8 coordinates."""
from time import perf_counter_ns
import numpy as np
import torch
from semantic_s_policy import ARMS,smooth,camera,gait,displacement,evidence,fuse
from standing_replay import forward,routing
from semantic_three_way import posture
from semantic_fusion_heads import visual_features
from rise_features import score
from train_safer_gcn_tcn import write_rows


def benchmark(out,z,take,a,model,heads,net,aux):
    trials=[]
    for ids,route in routing(z,take):
        for j,i in enumerate(ids):
            if z["scene"][i]=="Lobby" or a["old"][0,i]<0:
                continue
            r={k:route[k][32*j:32*j+32] for k in ("segment","tid")}
            trials.append((i,[(np.array([0]),r)]))
    if len(trials)!=118:
        raise ValueError("Timing cohort")

    def one(arm,i,routes):
        u=take[i]
        x,f,ns=z["X"][i],z["frame"][i],z["rgb_ns"][i]
        v=smooth(x,f,ns,u) if arm in ("S1","S5") else x
        base=forward(v[None],z["boxes"][i:i+1],routes,[net],aux)
        geo,q=posture(v,u,f)
        if arm in ("S2","S5"):
            motion,g,_=camera(z["boxes"][i],f,ns,u,z["flow"][i])
        else:
            motion,g,_=visual_features(z,i,u)
        post=q*score(geo[None],model["heads"]["pose"]).clip(-3,3)
        cam=g*score(motion[None],model["heads"]["visual"]).clip(-3,3)
        swing=radar=np.full(1,np.nan)
        if arm in ("S3","S5"):
            swing=evidence(gait(x,f,ns,u)[None],heads["gait"])
        if arm in ("S4","S5"):
            r=displacement(z["world"][i],z["stamp"][i],z["usable"][i])
            radar=evidence(r[None],heads["radar"])
        return fuse(arm,(base,post),(base,post),cam,a["laser"][i:i+1],a["gate"][i:i+1],
                    cam,swing,radar,model["coef"])[0]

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
        times=np.array([r["ms"] for r in rows if r["arm"]==arm])
        stats.append(dict(arm=arm,n=len(times),median_ms=np.median(times),
                          p95_ms=np.percentile(times,95),mean_ms=times.mean()))
    write_rows(out/"timing_samples.csv",rows)
    write_rows(out/"timing.csv",stats)
