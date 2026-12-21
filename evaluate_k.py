"""Paired K and archived F predictions. Match each condition before scoring."""
import hashlib
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from train_k import t, parents, MAP, FIRST, REFERENCE, Memory, ReferenceGCNTCN
from report_f_debias import decode, metrics, summary, paired
from evaluate_xrf_sitting import cohort


def verify(root):
    from repeat_k import settings
    seed=t.read(root/"config.json")["seed"]
    cfg=parents() if seed==2026 else settings(seed)
    t.require(cfg==t.read(root/"config.json"),"Training config")
    for name,h in t.read(root/"receipt.json").items():
        t.checked(root/name,h)
    for stage in ("gate","memory"):
        traces={a:t.rows(root/a/stage/"masks.csv") for a in cfg.get("arms",("K1","K2","K3"))}
        for i in range(max(map(len,traces.values()))):
            group=[r[i] for r in traces.values() if i<len(r)]
            t.require(len({(r["order_sha256"],r["mask_sha256"]) for r in group})==1,"Unmatched corruption")
            t.require(len({r["mirror"] for r in group if "mirror" in r})<=1,"Mirror mismatch")
        for arm,trace in traces.items():
            folder=root/arm/stage
            hist=t.rows(folder/"history.csv")
            met=t.read(folder/"metrics.json")
            selected=max(hist,key=lambda r:(float(r["macro_f1"]),-float(r["val_loss"])))
            n=met["best_epoch"]
            t.require(len(trace)==len(hist)==met["epochs"] and int(selected["epoch"])==n and
                      (len(hist)==12 if stage=="memory" else len(hist)==min(100,n+15)),"Selection")
            t.checked(folder/"best.pth",met["sha"])
    return cfg


def run(root):
    audits=t.engine(t.OST.resolve())
    cfg=verify(root)
    source=Path(cfg.get("source",FIRST))
    out=root/datetime.now().strftime("eval_%Y%m%d_%H%M%S")
    print(out,flush=True)
    snap=out/"snapshot"
    snap.mkdir(parents=True)
    receipt=t.read(t.checked(source/"inference_receipt.json",t.read(source/"verification.json")["inference"]))
    task=t.read(t.checked(source/"snapshot/config.json",receipt["snapshot"]["config.json"]))
    t.checked(task["features"],task["sha"])
    models={}
    for arm in cfg["parents"]:
        parent=MAP[arm]
        original=arm=="K0" and cfg["seed"]==2026
        folder=REFERENCE/"J3" if original else root/arm/"memory"
        met=t.read(folder/"metrics.json")
        sha=met["checkpoint_sha256"] if original else met["sha"]
        gate=cfg["gate_sha"] if original else t.checksum(root/arm/"gate/best.pth")
        base=task["models"][parent]
        t.require(cfg["parents"][arm]==base,"Incorrect F pairing")
        models[arm]=dict(base,adapter=str(t.checked(folder/"best.pth",sha)),adapter_sha=sha,
                         variant="J3" if original else arm,selected=met["best_epoch"],gate_sha=gate)
    for name in ("baseline_model.py","masked_gcn_tcn.py","data.py","outages.py","task_spec.json"):
        shutil.copyfile(t.checked(source/"snapshot"/name,receipt["snapshot"][name]),snap/name)
    for src,dest in [("gh","history"),("i","gate"),("j","memory")]:
        shutil.copyfile(t.HERE/f"ost_fusion_{src}/model.py",snap/(dest+"_model.py"))
    shutil.copyfile(t.HERE/"ost_f_debias/eval.py",snap/"eval.py")
    task["models"]=models
    t.write_json(snap/"config.json",task)
    lock=audits.hashes(snap)
    files={p.name:t.checksum(p) for p in snap.iterdir()}
    result=audits.evaluate(snap,mode="full",split="validation")
    audits.protect(snap,lock)
    for name,h in files.items():
        t.checked(snap/name,h)
    t.require(result["features"]==task["sha"] and result["xrf_windows"]==112,"Unexpected replay")
    t.write_json(out/"inference.json",result)
    t.write_json(out/"receipt.json",dict(files=files,training=t.checksum(root/"receipt.json"),
                 inference=t.checksum(out/"inference.json"),engine=t.REV))
    return out


@torch.no_grad()
def report(out):
    root=out.parent
    cfg=verify(root)
    receipt=t.read(out/"receipt.json")
    t.checked(root/"receipt.json",receipt["training"])
    for name,h in receipt["files"].items():
        t.checked(out/"snapshot"/name,h)
    task=t.read(out/"snapshot/config.json")
    raw=t.read(t.checked(out/"inference.json",receipt["inference"]))["predictions"]
    src=Path(cfg.get("source",FIRST))
    old=t.read(t.checked(src/"inference_receipt.json",t.read(src/"verification.json")["inference"]))
    prev=t.read(t.checked(src/"inference.json",old["files"]["inference.json"]))["predictions"]
    predictions={}; checks=0
    for source,n in [("validation",5157),("xrf",112),("xrf_tracked",112)]:
        predictions[source]={}
        for k,r in raw[source].items():
            prior=prev[source][k]
            t.require(r["inputs"]==prior["inputs"],"Unequal perturbation")
            predictions[source][k]={a:decode(p,n) for a,p in {**prior["predictions"],**r["predictions"]}.items()
                                    if a in MAP or a in MAP.values()}
            checks+=1
    t.require(checks==175,"Incomplete")
    d=cohort()
    folder=Path(cfg["data"])
    meta=t.read(t.checked(folder/"windows.json",cfg["windows_sha256"]))
    with np.load(t.checked(folder/"validation.npz",meta["splits"]["validation"]["sha256"])) as a:
        y,domain=a["y"],a["domain"]
    torch.set_num_threads(2)
    with np.load(t.checked(task["features"],task["sha"])) as inp:
        views={"xrf":(d["X"],d["motion"]),"xrf_tracked":(inp["u"],inp["b"])}
    verified=0
    for arm,m in task["models"].items():
        score=metrics(y,predictions["validation"]["clean"][arm])
        met=t.read(Path(m["adapter"]).parent/"metrics.json")
        t.require(score["confusion"]==met["validation"]["confusion_matrix"],"Validation mismatch")
        if arm=="K0" and cfg["seed"]==2026:
            v=predictions["validation"]["clean"][arm]
            t.require(hashlib.sha256(v.astype("<i8").tobytes()).hexdigest()==met["prediction_sha256"],"J3 mismatch")
        base=ReferenceGCNTCN()
        base.load_state_dict(torch.load(t.checked(m["weights"],m["sha"]),map_location="cpu",weights_only=True)["state_dict"])
        state=torch.load(t.checked(m["adapter"],m["adapter_sha"]),map_location="cpu",weights_only=True)
        net=Memory(base,state["gate"],"J3")
        net.restore(state)
        net.eval()
        for source,(x,b) in views.items():
            for scenario in ("clean","pose_tail_16"):
                z=x.copy(); v=b.copy()
                if scenario!="clean":
                    z[:,16:]=0
                if arm in ("K2","K3"):
                    v[:,:,2:4]=0
                p=net(torch.from_numpy(z),torch.from_numpy(v)).argmax(1).numpy()
                t.require(np.array_equal(p,predictions[source][scenario][arm]),"CPU replay")
                verified+=len(p)
    overview=[]; details=[]; pairs=[]
    for name,source,truth,idx in [("Combined","validation",y,slice(None)),("SAFER","validation",y,domain=="SAFER"),
                 ("UP-Fall","validation",y,domain=="UP-Fall"),("XRF55","xrf",d["y"],slice(None)),
                 ("Tracked","xrf_tracked",d["y"],slice(None))]:
        external=source!="validation"
        for arm in [*cfg["parents"],*(MAP[a] for a in cfg["parents"])]:
            rec={}
            for k,g in predictions[source].items():
                stat=metrics(truth[idx],g[arm][idx])
                rec[k]=stat
                details.append(dict(domain=name,arm=arm,scenario=k,**stat))
            for field in (["sit_recall"] if external else ["macro_f1","sit_recall","false_sit"]):
                stats=summary(rec,field)
                stats.pop("tracked",None)
                overview.append(dict(domain=name,arm=arm,measure=field,**stats))
        if external:
            for k in ("clean","pose_tail_16"):
                g=predictions[source][k]
                for a,b in [("K0","K1"),("K0","K2"),("K0","K3"),("F3","K3"),("K1","K3")]:
                    if b not in cfg["parents"]:
                        continue
                    pairs.append(dict(domain=name,scenario=k,baseline=a,arm=b,**paired(g[a],g[b],d["group"])))
    for name,items in [("conditions",details),("overview",overview),("paired",pairs)]:
        t.write_rows(out/(name+".csv"),items)
    t.write_json(out/"verification.json",dict(status="PASS",seed=cfg["seed"],test_used=False,cpu_predictions=verified,
              conditions=checks,engine=t.REV,script=t.checksum(Path(__file__)),
              files={p.name:t.checksum(p) for p in out.iterdir() if p.is_file()}))
    print("PASS",out)


if __name__=="__main__":
    p=Path(sys.argv[1]).resolve()
    report(p if (p/"inference.json").exists() else run(p))
