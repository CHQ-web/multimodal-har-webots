"""Frozen three-class M10 comparison with separate lobby-trained binary evidence."""
import numpy as np
import torch
from diagnose_semantic_walk import get,REFERENCE,SHA,PARENT
from semantic_p4 import dataset,weights,predictor,t
from standing_replay import classify,routing
from semantic_s_policy import ARMS,smooth,camera,gait,displacement,heads_for,evidence,fuse
from semantic_s_metrics import report
from rise_features import score


def motion_cache(root):
    # Accept a local re-extraction only if the numeric cache and its sources match.
    for folder in sorted(root.glob("motion_*"),reverse=True):
        if not (folder/"verification.json").exists():
            continue
        receipt=t.read(folder/"verification.json")
        if receipt.get("status")!="PASS" or receipt.get("reference")!=SHA:
            continue
        t.require(receipt["engine"]==t.REV and not receipt["test_used"] and
                  receipt["task"]=="motion","Invalid cache")
        for name,h in receipt["code"].items():
            t.checked(t.HERE/name,h)
        for name,h in receipt["files"].items():
            t.checked(folder/name,h)
        return folder
    raise ValueError("Run motion first")


def data(folder):
    ref,a=get(REFERENCE,SHA)
    proof,p=get(PARENT,ref["parent"])
    model=t.read(t.checked(REFERENCE/"model.json",ref["files"]["model.json"]))
    d=dataset()
    take=p["accepted"]
    keep=d["split"]!="train"
    for k in ("window_id","y","scene","split","track_id"):
        np.testing.assert_array_equal(d[k],p[k])
        np.testing.assert_array_equal(d[k][keep],a[k])
    with np.load(folder/"motion.npz") as f:
        np.testing.assert_array_equal(d["window_id"],f["window"])
        d.update({k:f[k] for k in ("flow","world","stamp","good")})
    d["usable"]=take&d["good"]&d["lidar_mask"][:,:,0]
    bank=dict(gait=np.stack([gait(x,f,s,u) for x,f,s,u in zip(d["X"],d["frame"],d["rgb_ns"],take)]),
              radar=np.stack([displacement(x,s,u) for x,s,u in zip(d["world"],d["stamp"],d["usable"])]))
    train=(~keep)&(p["pred"][0,0]>=0)
    t.require(train.sum()==model["training_windows"] and keep.sum()==151 and
              ref["seeds"]==proof["seeds"],"Cohort drift")
    t.require(not set(d["track_id"][train])&set(d["track_id"][keep&(d["scene"]=="Lobby")]),"Track leak")
    heads=heads_for(bank,d["y"],d["track_id"],train)
    z={k:v[keep] for k,v in d.items()}
    for key,v in bank.items():
        z[key+"_x"]=v[keep]
    a.update(old=a["pred"][ref["arms"].index("M10")],laser=a["radar"]*a["gate"],seeds=ref["seeds"])
    return z,take[keep],a,model,heads


def evaluate(out,z,take,a,model,heads,nets,aux):
    routes=list(routing(z,take))
    x=z["X"].copy()
    for ids,_ in routes:
        x[ids]=smooth(z["X"][ids].reshape(-1,17,4),z["frame"][ids].ravel(),
                      z["rgb_ns"][ids].ravel(),take[ids].ravel()).reshape(-1,32,17,4)
    np.testing.assert_array_equal(x[...,2:],z["X"][...,2:])
    raw,filtered=[classify(dict(z,X=v),take,routes,nets,aux,model,a["laser"]) for v in (z["X"],x)]
    np.testing.assert_array_equal(raw[0],a["pred"][0])
    np.testing.assert_array_equal(raw[3],a["old"])
    xx,g,ratio=map(np.asarray,zip(*(camera(*v) for v in zip(z["boxes"],z["frame"],z["rgb_ns"],take,z["flow"]))))
    cam=g*score(xx,model["heads"]["visual"]).clip(-3,3)
    swing,radar=[evidence(z[k+"_x"],heads[k]) for k in ("gait","radar")]
    pred,values=map(np.stack,zip(*(fuse(arm,raw[:2],filtered[:2],raw[2],a["laser"],a["gate"],
        cam,swing,radar,model["coef"]) for arm in ARMS)))
    np.testing.assert_array_equal(pred[0],a["old"])
    np.testing.assert_array_equal(pred[1],filtered[3])
    for k,feat in ((3,swing),(4,radar)):
        missing=~np.isfinite(feat)
        np.testing.assert_array_equal(pred[k][:,missing],pred[0][:,missing])
    report(out,z,a["seeds"],pred,values,ratio,swing,radar,np.expm1(z["radar_x"][:,1]))
    np.savez_compressed(out/"features.npz",gait=z["gait_x"],radar=z["radar_x"],cam=raw[2],
        corrected=cam,raw_base=raw[0],filtered_base=filtered[0],raw_pose=raw[1],filtered_pose=filtered[1])


def run(out,task):
    folder=motion_cache(out.parent)
    z,take,a,model,heads=data(folder)
    t.write_json(out/"heads.json",heads)
    models,*aux=weights()
    t.require([m["training_seed"] for m in models]==a["seeds"],"Seed drift")
    torch.set_float32_matmul_precision("high")
    nets=[predictor(m) for m in models]
    evaluate(out,z,take,a,model,heads,nets,aux)
    code=["semantic_s_eval.py","semantic_s_policy.py","semantic_s_metrics.py","standing_replay.py",
          "semantic_three_way.py","semantic_fusion_heads.py","rise_features.py","semantic_three_report.py"]
    if task=="full":
        from semantic_s_speed import transitions
        torch.set_float32_matmul_precision("highest")
        transitions(out,folder,heads,[predictor(m) for m in models],aux,model)
        code.append("semantic_s_speed.py")
    else:
        from semantic_s_timing import benchmark
        benchmark(out,z,take,a,model,heads,nets[0],aux)
        code.append("semantic_s_timing.py")
    return code,dict(seeds=a["seeds"],reference=SHA,matched=int(a["old"].size),
        cache=t.checksum(folder/"verification.json"),device=torch.cuda.get_device_name(0))
