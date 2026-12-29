"""Fit on lobby train only, replay the S reference cohort unchanged."""
import numpy as np
import torch
from semantic_p4 import t,dataset,weights,predictor
from diagnose_semantic_walk import get,SHA,PARENT,REFERENCE,rows
from semantic_fusion_heads import radar_features
from semantic_t_policy import ARMS,CONTROL,pose_bank,train,infer
from standing_replay import routing,classify
from rise_features import score

SOURCE=t.RESULTS/"semantic_s/full_20261230_032743_186421"
MOTION=t.RESULTS/"semantic_s/motion_20261230_031957_786039"
LOCK="686119ef0a26ecb228c15a338b7f7ae1220015b5bd2c86371d5df31db02ca8b1"


def verify(path,h):
    v=t.read(t.checked(path/"verification.json",h))
    t.require(v["status"]=="PASS" and not v["test_used"] and v["engine"]==t.REV and
              v["reference"]==SHA,"Bad S reference")
    for file,sha in v["code"].items():
        t.checked(t.HERE/file,sha)
    for file,sha in v["files"].items():
        t.checked(path/file,sha)
    return v


def cohort():
    s=verify(SOURCE,LOCK)
    verify(MOTION,s["cache"])
    r,a=get(REFERENCE,SHA)
    proof,p=get(PARENT,r["parent"])
    model=t.read(t.checked(REFERENCE/"model.json",r["files"]["model.json"]))
    z=dataset()
    keep=z["split"]!="train"
    for k in ("window_id","scene","track_id","y","split"):
        np.testing.assert_array_equal(z[k],p[k])
        np.testing.assert_array_equal(z[k][keep],a[k])
    take=p["accepted"]
    base=p["pred"][0]
    tr=~keep&(base[0]>=0)
    t.require(np.all((base>=0)==(base[0]>=0)) and np.all(z["scene"][tr]=="Lobby") and
              not set(z["track_id"][tr])&set(z["track_id"][keep&(z["scene"]=="Lobby")])
              and tr.sum()==114 and keep.sum()==151 and s["seeds"]==proof["seeds"]==r["seeds"],"Split")
    b=pose_bank(z["X"],z["frame"],z["rgb_ns"],take)
    with np.load(MOTION/"motion.npz") as f:
        np.testing.assert_array_equal(z["window_id"],f["window"])
        mask=take&f["good"]&z["lidar_mask"][:,:,0]
        radar=z["lidar"][:,:,0]
        x,g,n=map(np.asarray,zip(*(radar_features(s,u,v,k[:,4],k[:,3],False)
                for s,u,v,k in zip(f["stamp"],f["world"],mask,radar))))
    np.testing.assert_array_equal(n,p["L8_scans"])
    b["laser_x"]=np.where(g[:,None]>0,x,np.nan)
    b["laser_support"]=np.c_[np.minimum(1,n/12),p["L8w_gain"]]
    heads=train({k:v[tr] for k,v in b.items()},base[:,tr],z["y"][tr],z["track_id"][tr])
    for k in ("mu","sd","beta"):
        np.testing.assert_allclose(heads["laser"]["cue"][k],model["heads"]["L8"][k],atol=1e-8)
        np.testing.assert_allclose(heads["gait"]["cue"][k],
            t.read(SOURCE/"heads.json")["gait"]["head"][k],atol=1e-8)
    b["laser_score"]=np.where(g>0,score(x,heads["laser"]["cue"]).clip(-3,3),np.nan)
    np.testing.assert_allclose(np.nan_to_num(b["laser_score"][keep]),a["radar"],atol=1e-7)
    a.update(seeds=s["seeds"],laser=a["radar"]*a["gate"])
    return {k:v[keep] for k,v in z.items()},take[keep],a,model,heads,{k:v[keep] for k,v in b.items()}


def run(out,task):
    from semantic_t_metrics import report
    z,take,a,model,heads,b=cohort()
    t.write_json(out/"heads.json",heads)
    models,*aux=weights()
    t.require([m["training_seed"] for m in models]==a["seeds"],"Seed drift")
    torch.set_float32_matmul_precision("high")
    nets=[predictor(m) for m in models]
    base,post,cam,old=classify(z,take,list(routing(z,take)),nets,aux,model,a["laser"])
    np.testing.assert_array_equal(base,a["pred"][0])
    audit={}
    pred=np.stack([infer(arm,b,base,post,cam,a["laser"],model["coef"],heads,
                         audit if arm=="T5" else None) for arm in ARMS+(CONTROL,)])
    np.testing.assert_array_equal(pred[0],old)
    with np.load(SOURCE/"predictions.npz") as f:
        np.testing.assert_array_equal(z["window_id"],f["window"])
        np.testing.assert_array_equal(pred[:2],f["pred"][[0,3]])
        np.testing.assert_array_equal(pred[2],np.where(pred[0]==2,2,np.where(pred[1]==2,pred[0],pred[1])))
    for j in (4,5,6):
        np.testing.assert_array_equal(pred[3]==2,pred[j]==2)
    np.testing.assert_array_equal(pred[4][:,a["laser"]==0],pred[5][:,a["laser"]==0])
    report(out,z,a["seeds"],pred,b,audit)
    code=["semantic_t_eval.py","semantic_t_policy.py","semantic_t_metrics.py","semantic_r_speed.py",
          "semantic_s_policy.py","semantic_p4.py","semantic_three_way.py","standing_replay.py","rise_features.py"]
    if task=="full":
        from semantic_t_speed import transitions
        torch.set_float32_matmul_precision("highest")
        transitions(out,MOTION,SOURCE,heads,[predictor(m) for m in models],aux,model)
        code.append("semantic_t_speed.py")
    else:
        from semantic_t_timing import benchmark
        benchmark(out,z,take,a,model,heads,nets[0],aux,b)
        code.append("semantic_t_timing.py")
    return code,dict(seeds=a["seeds"],reference=LOCK,matched=int(pred[:2].size),
                     device=torch.cuda.get_device_name(0))
