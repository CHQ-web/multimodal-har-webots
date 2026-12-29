"""Open-ScientistTwo local evaluation of eight paired RTMO inputs with fixed P4 routing."""
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import evaluate_xrf_sitting as t
from semantic_visual_extract import ROOT, ARMS, WEIGHT
from visual_dependency_metrics import native, jitter, pose_metrics, joint_metrics

METRICS = ("correct_share","walk_recall","stand_recall","sit_recall","walk_stand","stand_walk",
           "sit_stand","stand_sit","macro_f1")


def load_arms(folder, z):
    from diagnose_semantic_standing import LOCK
    cfg = t.read(folder/"config.json")
    t.require(cfg["engine"]==t.REV and cfg["parent"]==LOCK and cfg["weights"]==WEIGHT
              and cfg["arms"]==list(ARMS) and cfg["runtime"]["provider"]=="CUDAExecutionProvider",
              "Extraction source")
    t.checked(t.HERE/"semantic_visual_extract.py",cfg["source"])
    hashes = t.read(folder/"extraction.json")
    data = {}
    for arm in ARMS:
        with np.load(t.checked(folder/(arm+".npz"),hashes[arm]),allow_pickle=False) as f:
            np.testing.assert_array_equal(f["window"],z["window_id"])
            x = f["X"]
            t.require(x.shape==z["X"].shape and np.isfinite(x).all() and
                      np.isin(x[...,3],[0,1]).all() and (x[x[...,3]==0]==0).all(),
                      "Invalid pose tensor")
            np.testing.assert_array_equal(x[...,2]>=.3,x[...,3]>0)
            data[arm] = dict(f)
    np.testing.assert_allclose(data["V0"]["X"],z["X"],rtol=0,atol=1e-6)
    return data


def evaluate(out):
    import torch
    from train_safer_gcn_tcn import write_rows
    from diagnose_semantic_standing import weights, predictor, routing, classify, measure, inputs, LOCK
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    z,_,accepted,cases,prior,model = inputs()
    arms = load_arms(out.parent,z)
    routes = list(routing(z,accepted))
    models,*heads = weights()
    t.require([c["training_seed"] for c in models]==prior["seeds"],"Seeds")
    nets = [predictor(c) for c in models]
    y,old = z["y"],prior["m"]
    use = native(z)
    common = np.logical_and.reduce([v["X"][...,3]>.5 for v in arms.values()])
    summary,per_seed,by_window,joints,subsets = [],[],[],[],[]
    all_p,all_base,confusions = [],[],{}
    groups = {key:z["scene"]==key for key in ("F4","F8")}
    groups.update({name:y==k for k,name in enumerate(("Walking","Standing","Sitting"))})
    groups["Standing_errors"] = cases
    for arm,item in arms.items():
        x = item["X"]
        p4,post,cam,p = classify(dict(z,X=x),accepted,routes,nets,heads,model,prior["radar"])
        np.testing.assert_array_equal(p<0,old<0)
        np.testing.assert_allclose(cam,prior["cam"],atol=1e-6)
        if arm == "V0":
            np.testing.assert_array_equal(p4,prior["p4"])
            np.testing.assert_array_equal(p,old)
            np.testing.assert_allclose(post,prior["post"],atol=1e-6)
        all_p.append(p)
        all_base.append(p4)
        residual = jitter(x,z,common)
        def quality(mask):
            return pose_metrics(x,item["full"],item["crop"],mask,residual)
        joints.extend(dict(arm=arm,**r) for r in joint_metrics(x,z["X"],use))
        for group,sel in groups.items():
            subsets.append(dict(arm=arm,subset=group,windows=int(sel.sum()),
                correct_share=float((p[:,sel]==y[sel]).mean()),**quality(use & sel[:,None])))
        scores = []
        for j,seed in enumerate(prior["seeds"]):
            m,cm = measure(y,p[j],old[j])
            confusions[f"{arm}_{seed}"] = cm.tolist()
            row = dict(arm=arm,seed=seed,covered=m["covered"],
                       **{k:m[k] for k in METRICS})
            scores.append(row)
            per_seed.append(row)
        fixed = (p==y)&(old!=y)
        lost = (p!=y)&(old==y)
        summary.append(dict(arm=arm,**quality(use),crop_calls=int(item["calls"]),
            action_coverage=float((p>=0).mean()),corrected=int(fixed.sum()),lost=int(lost.sum()),
            changed_windows=int((p!=old).any(axis=0).sum()),
            **{k:np.mean([s[k] for s in scores]) for k in METRICS}))
        for i in range(len(y)):
            m = use[i]
            by_window.append(dict(arm=arm,window=z["window_id"][i],scene=z["scene"][i],
                track=z["track_id"][i],frame=z["frame"][i,0],label=y[i],native=m.sum(),
                pose=(x[i,m,:,3].sum(1)>=6).mean(),knee=x[i,m,13:15,3].mean(),
                ankle=x[i,m,15:17,3].mean(),both_knees=x[i,m,13:15,3].all(1).sum(),
                both_ankles=x[i,m,15:17,3].all(1).sum(),standing_case=int(cases[i]),
                corrected=fixed[:,i].sum(),lost=lost[:,i].sum(),
                predictions=" ".join(map(str,p[:,i])),post=post[i],cam=cam[i],radar=prior["radar"][i]))
    for name,data in dict(summary=summary,per_seed=per_seed,by_window=by_window,
                          joints=joints,subsets=subsets).items():
        write_rows(out/(name+".csv"),data)
    t.write_json(out/"confusion.json",confusions)
    np.savez_compressed(out/"predictions.npz",arms=ARMS,y=y,window=z["window_id"],
                        pred=all_p,p4=all_base,accepted=accepted,seeds=prior["seeds"])
    t.write_json(out/"verification.json",dict(status="PASS",engine=t.REV,parent=LOCK,test_used=False,
        seeds=prior["seeds"],baseline_matched=int(old.size),windows=len(y),counts=np.bincount(y).tolist(),
        person_frames=int(use.sum()),frames=1817,routing_fixed=True,radar_fixed=True,arms=ARMS,
        inputs={n:t.checksum(out.parent/n) for n in ("config.json","extraction.json")},
        code={n:t.checksum(t.HERE/n) for n in ("evaluate_visual_dependency.py","visual_dependency_metrics.py",
              "semantic_visual_extract.py","diagnose_semantic_standing.py","standing_replay.py",
              "semantic_p4.py","semantic_three_way.py","semantic_three_report.py","mot_crop_ablation.py",
              "semantic2d_crop_cache.py","recover_occluded_pose.py")},
        files={p.name:t.checksum(p) for p in sorted(out.iterdir())}))


if __name__=="__main__":
    folder = Path(sys.argv[1]).resolve()
    if len(sys.argv)==2:
        t.require(folder.parent==ROOT.resolve(),"Unknown run")
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out = folder/datetime.now().strftime("evaluation_%Y%m%d_%H%M%S_%f")
        out.mkdir()
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(out),"worker"],t.HERE,timeout=900)
        t.require(t.read(out/"verification.json")["status"]=="PASS","Missing receipt")
        print("PASS",out)
    else:
        import torch
        t.require(folder.parent.parent==ROOT.resolve() and not any(folder.iterdir()),"Output not empty")
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            evaluate(folder)
