"""Paired Open-ScientistTwo development replay, Semantic2D and SAFER."""
import os
import sys
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import evaluate_xrf_sitting as t
from semantic_r_policy import ARMS, MEMORY, RADAR, KEYS, risk_sequence, fuse

ROOT = t.RESULTS/"semantic_r"
Q = t.RESULTS/"semantic_q"
RAD = Q/"radar_20261230_014054_305054"
WARN = Q/"warning_20261230_014228_223369"
RSHA = "5577f29817cdb550aed1672c4f76b621d47c7e5c3bd44db082bc6faffad4cfe0"
WSHA = "dd7696ddacf4b3e5fa6de4e0d4e2fac3ec5a95cda1ba0422b6e2c1ec30de4036"


def load():
    from diagnose_semantic_walk import get, REFERENCE,SHA,PARENT,REVIEW,BASE
    from semantic_p4 import dataset,sequences
    from standing_replay import routing
    from rise_features import score
    ref,a = get(REFERENCE,SHA)
    proof,p = get(PARENT,ref["parent"])
    model = t.read(t.checked(REFERENCE/"model.json",ref["files"]["model.json"]))
    t.checked(REVIEW/"audit.json",proof["audit"])
    data = dataset()
    keep = data["split"]!="train"
    for key in ("y","window_id","scene","track_id","split"):
        np.testing.assert_array_equal(data[key],p[key])
        np.testing.assert_array_equal(data[key][keep],a[key])
    z = {k:v[keep] for k,v in data.items()}
    accepted = p["accepted"][keep]
    routes = list(routing(z,accepted))
    t.require(len(z["y"])==151 and proof["seeds"]==ref["seeds"],"Reference")
    for ids in sequences(z):
        t.require(len(set(z["y"][ids]))==1,"Check for newly available labelled transitions")
    for folder,sha in ((RAD,RSHA),(WARN,WSHA)):
        v = t.read(t.checked(folder/"verification.json",sha))
        t.require(v["status"]=="PASS" and v["engine"]==t.REV and not v["test_used"],"Q reference")
        for file,h in v["code"].items():
            t.checked(t.HERE/file,h)
        for file,h in v["files"].items():
            t.checked(folder/file,h)
    risk_heads = t.read(WARN/"warning_heads.json")
    heads = {}
    for scene,source in (("F4","F8"),("F8","F4")):
        h = risk_heads["skeleton_3_"+scene+"_pose"]
        t.require(h["keys"]==KEYS and h["train"]==source,"Warning leakage")
        heads[scene] = [h]
    heads["Lobby"] = heads["F4"]+heads["F8"]
    q = t.read(RAD/"binary_heads.json")
    def predict_q(v,h):
        ok = np.isfinite(v).all(axis=1)
        return np.where(ok,score(v,h),np.nan)
    with np.load(RAD/"features.npz") as f:
        np.testing.assert_array_equal(data["window_id"],f["window"])
        q1,q2 = [predict_q(f[k][keep],q[k]) for k in ("Q1","Q2")]
    crop = np.zeros_like(z["frame"],float)
    receipt = t.read(BASE/"verification.json")
    scenes = t.read(t.checked(BASE/"snapshot/config.json",receipt["snapshot"]["config.json"]))["scenes"]
    for sc in scenes:
        ix = np.flatnonzero(z["scene"]==sc["code"])
        src = sc["files"]["pose"]
        wanted = set(z["frame"][ix].ravel())
        with t.checked(src["path"],src["sha"]).open(encoding="utf8") as fp:
            frames = {i:json.loads(line) for i,line in enumerate(fp) if i in wanted}
        for i in ix:
            for j,f in enumerate(z["frame"][i]):
                fr = frames[f]
                person, = [u for u in fr["tracks"] if u["track_id"]==z["track_id"][i]]
                t.require(fr["rgb_ns"]==z["rgb_ns"][i,j] and sum(person["mask"])==z["X"][i,j,:,3].sum(),"Pose clock")
                crop[i,j] = person["source"]=="crop"
    a.update(q1=q1,q2=q2,old=a["pred"][ref["arms"].index("M10")],laser=a["radar"]*a["gate"],
             crop=crop,seeds=ref["seeds"])
    return z,accepted,routes,heads,a,model


def transform(z,accepted,routes,heads,crop):
    cur,risks = np.ones_like(crop),np.ones_like(crop)
    held,edits = z["X"].copy(),np.zeros_like(crop,int)
    for ids,_ in routes:
        c,h,x,n = risk_sequence(z["X"][ids].reshape(-1,17,4),z["frame"][ids].ravel(),
            z["rgb_ns"][ids].ravel(),crop[ids].ravel(),accepted[ids].ravel(),heads[z["scene"][ids[0]]])
        cur[ids],risks[ids] = c.reshape(-1,32),h.reshape(-1,32)
        held[ids],edits[ids] = x.reshape(-1,32,17,4),n.reshape(-1,32)
    np.testing.assert_array_equal(z["X"][...,2:],held[...,2:])
    return cur,risks,held,edits


def report(out,z,a,results,cur,risk,edits,audits):
    from semantic_three_report import measure
    from train_safer_gcn_tcn import write_rows
    sm,per,detail,cm = [],[],[],{}
    y,old = z["y"],a["old"]
    groups = dict(All=np.ones(len(y),bool),Floors=z["scene"]!="Lobby",Lobby=z["scene"]=="Lobby",
                  F4=z["scene"]=="F4",F8=z["scene"]=="F8")
    for arm,p,d in zip(ARMS,results,audits):
        np.testing.assert_array_equal(p<0,old<0)
        for subset,ix in groups.items():
            metrics = []
            for j,s in enumerate(a["seeds"]):
                m,confusion = measure(y[ix],p[j,ix],old[j,ix])
                x = dict(swaps=m["swaps"],swap_rate=m["swap_rate"],walk_stand=m["walk_stand"],
                         stand_walk=m["stand_walk"],walk_recall=m["walk_recall"],
                         stand_recall=m["stand_recall"],sit_recall=m["sit_recall"],
                         coverage=m["covered"]/ix.sum(),macro_f1=m["macro_f1"],correct=m["correct_share"])
                per.append(dict(subset=subset,arm=arm,seed=s,**x))
                metrics.append(x)
                cm[f"{subset}_{arm}_{s}"] = confusion.tolist()
            pred,ref,label = p[:,ix],old[:,ix],y[ix]
            error = ((ref==0)&(label==1))|((ref==1)&(label==0))
            # Positive change towards the true class in the W vs St margin.
            delta = (d["scores"]-audits[0]["scores"])[:,ix]
            change = ((delta[...,1]-delta[...,0])*(2*label.astype(int)-1))[error]
            sm.append(dict(subset=subset,arm=arm,n=ix.sum(),**{k:np.mean([r[k] for r in metrics]) for k in x},
                 swaps_total=sum(r["swaps"] for r in metrics),fixed=(error&(pred==label)).sum(),
                 moved_sitting=(error&(pred==2)).sum(),lost=((ref==label)&(pred!=label)).sum(),
                 sit_lost=((ref==2)&(label==2)&(pred!=2)).sum(),sit_gain=((ref!=2)&(label==2)&(pred==2)).sum(),
                 changed_windows=(pred!=ref).any(0).sum(),closer=(change>1e-6).sum(),
                 farther=(change<-1e-6).sum(),tied=(abs(change)<=1e-6).sum(),
                 laser_changed=(abs(d["laser"][ix]-a["laser"][ix])>1e-6).sum()))
        for i in range(len(y)):
            detail.append(dict(window=z["window_id"][i],scene=z["scene"][i],track=z["track_id"][i],
                 first=z["frame"][i,0],label=y[i],arm=arm,cur=cur[i,-1],risk=risk[i,-1],
                 adjusted=edits[i].sum() if arm in MEMORY else 0,laser=d["laser"][i],
                 radar_source=("Q1" if np.isfinite(a["q1"][i]) else "Q2" if np.isfinite(a["q2"][i])
                               else "M10") if arm in RADAR else "M10",
                 predictions=" ".join(map(str,p[:,i])),changes=(old[:,i]!=p[:,i]).sum()))
    for name,data in dict(summary=sm,per_seed=per,by_window=detail).items():
        write_rows(out/(name+".csv"),data)
    t.write_json(out/"confusion.json",cm)
    np.savez_compressed(out/"predictions.npz",arms=ARMS,pred=results,y=y,window=z["window_id"],
                        scene=z["scene"],current=cur,risk=risk,edits=edits,seeds=a["seeds"],
                        **{k:np.stack([d[k] for d in audits]) for k in audits[0]})


def worker(out,task):
    import torch
    from standing_replay import classify
    from semantic_p4 import weights,predictor
    from evaluate_semantic_walk import SHA
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    z,accepted,routes,heads,a,model = load()
    models,*aux = weights()
    t.require([m["training_seed"] for m in models]==a["seeds"],"Seeds")
    nets = [predictor(m) for m in models]
    cur,risk,held,edits = transform(z,accepted,routes,heads,a["crop"])
    versions = [classify(dict(z,X=x),accepted,routes,nets,aux,model,a["laser"]) for x in (z["X"],held)]
    np.testing.assert_array_equal(versions[0][0],a["pred"][0])
    np.testing.assert_array_equal(versions[0][3],a["old"])
    np.testing.assert_allclose(versions[0][1],a["post"],atol=1e-6)
    np.testing.assert_allclose(versions[0][2],a["cam"],atol=1e-6)
    results,audits = [],[]
    for arm in ARMS:
        base,post,cam,_ = versions[int(arm in MEMORY)]
        audits.append({})
        results.append(fuse(arm,base,post,cam,a["laser"],model["coef"],cur[:,-1],risk[:,-1],a["q1"],a["q2"],
                            audit=audits[-1]))
    np.testing.assert_array_equal(results[0],a["old"])
    report(out,z,a,results,cur,risk,edits,audits)
    code = ["run_semantic_r.py","semantic_r_policy.py","standing_replay.py","semantic_three_way.py",
            "semantic_three_report.py","semantic_p4.py","rise_stability.py","continuous_safer.py"]
    if task=="full":
        from semantic_r_speed import transitions
        # Match the precision of archived SAFER K3 logits (no TF32).
        torch.set_float32_matmul_precision("highest")
        transitions(out,heads,[predictor(m) for m in models],aux,model)
        code.append("semantic_r_speed.py")
    if task=="timing":
        from semantic_r_benchmark import benchmark
        benchmark(out,z,accepted,heads,a,model,nets[0],aux)
        code.append("semantic_r_benchmark.py")
    t.write_json(out/"verification.json",dict(status="PASS",engine=t.REV,task=task,reference=SHA,
        radar=RSHA,warning=WSHA,seeds=a["seeds"],matched=int(a["old"].size),test_used=False,
        device=torch.cuda.get_device_name(0),code={k:t.checksum(t.HERE/k) for k in code},
        files={p.name:t.checksum(p) for p in sorted(out.iterdir())}))


if __name__=="__main__":
    task = sys.argv[1] if len(sys.argv)>1 else "full"
    t.require(task in ("core","full","timing"),"Unknown mode")
    if len(sys.argv)<3:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out = ROOT/datetime.now().strftime(task+"_%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True)
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),task,str(out)],t.HERE,
                timeout=1800,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"))
        t.require((out/"verification.json").is_file(),"No receipt")
        print("PASS",out)
    else:
        import torch
        out = Path(sys.argv[2]).resolve()
        t.require(out.parent==ROOT.resolve() and not any(out.iterdir()),"Need fresh output directory")
        with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
            worker(out,task)
