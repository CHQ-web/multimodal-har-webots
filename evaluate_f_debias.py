"""Verify paired F0-F3 training, then run a label-free Open-ScientistTwo inference snapshot."""
from datetime import datetime
from pathlib import Path
import shutil
import sys

import numpy as np
from evaluate_xrf_sitting import cohort, CLASSES
from verify_fusion_training import check_selection
from train_f_debias import (ARCHIVE, RESULTS, ARMS, HERE, OST, REV, checked, checksum,
                            rows, read, write_json, require, engine)

CONTROL = RESULTS/"fusion_acef_v2/20261218_144512_012703"
DIAG = RESULTS/"xrf_f_diagnosis/run_20261221_172653_129835"


def model_root(folder,cfg,arm):
    return ARCHIVE/"F" if cfg["frozen_F0"] and arm=="F0" else folder/arm


def validate(folder):
    cfg=read(folder/"config.json")
    require(cfg["arms"] in (list(ARMS),["F0","F2","F3"]) and cfg["engine"]==REV and not cfg["test_used"]
            and cfg["frozen_F0"]==(cfg["seed"]==2026),"Invalid training settings")
    prior=read(CONTROL/"verification.json")
    require(prior["status"]=="PASS" and not prior["test_used"],"Archive unverified")
    checked(ARCHIVE/"receipt.json",prior["training_receipt"])
    for root in (folder,ARCHIVE):
        for path,h in read(root/"receipt.json").items():
            checked(root/path,h)
    orig=read(ARCHIVE/"config.json")
    require(all(cfg[k]==orig[k] for k in orig.keys()-{"code","arms","seed"}),"Changed protocol")
    for name,h in cfg["code"].items():
        checked(HERE/name,h)
    models={}; traces={}; log=[]
    for arm in cfg["arms"]:
        root=model_root(folder,cfg,arm)
        metrics=read(root/"metrics.json")
        check_selection(root,cfg,metrics,40003)
        require(not metrics["test_used"],"Unexpected split")
        traces[arm]=rows(root/"training_masks.csv")
        require(len(traces[arm])==metrics["epochs_run"],"Missing masks")
        def record(path,sha,epoch):
            return dict(arm=arm,weights=str(checked(path,sha)),sha=sha,epoch=epoch)
        epoch=metrics["best_epoch"]
        models[arm]=record(root/"best.pth",metrics["checkpoint_sha256"],epoch)
        models[arm+"_10"]=(models[arm] if epoch==10 else
                            record(root/"epoch10.pth",metrics["epoch10_sha"],10))
        log.append(dict(arm=arm,epoch=epoch,epochs=metrics["epochs_run"],seconds=metrics["training_seconds"],
                        dropout=sum(int(r["dropped"]) for r in traces[arm])/sum(int(r["visible"]) for r in traces[arm]),
                        mirrored=sum(int(r.get("flipped",0)) for r in traces[arm])/(40003*len(traces[arm]))))
    for i in range(max(map(len,traces.values()))):
        active={a:t[i] for a,t in traces.items() if i<len(t)}
        require(len({(r["order_sha256"],r["mask_sha256"]) for r in active.values()})==1,"Unpaired masks")
        flips=[r["flip_sha256"] for a,r in active.items() if a in ("F2","F3")]
        require(len(set(flips))<=1 and all(flips),"Unpaired reflection")
    return cfg,models,log


def prepare(folder,snap):
    cfg,models,log=validate(folder)
    proof=read(DIAG/"verification.json")
    require(proof["status"]=="PASS" and not proof["test_used"],"Missing paired XRF55 inputs")
    d=cohort()
    path=checked(DIAG/"features.npz",proof["files"]["features.npz"])
    with np.load(path) as a:
        features={k:a[k] for k in ("val","vm","x","m","u","b")}
    data=Path(cfg["data"])
    meta=read(checked(data/"windows.json",cfg["windows_sha256"]))
    with np.load(checked(data/"validation.npz",meta["splits"]["validation"]["sha256"])) as a:
        for key,values in [("val",a["X"]),("vm",a["motion"]),("x",d["X"]),("m",d["motion"])]:
            require(np.array_equal(features[key],values),"Changed "+key)
    out=snap.parent
    f=out/"inputs.npz"
    np.savez(f,**features)
    for name in ("baseline_model.py","masked_gcn_tcn.py"):
        shutil.copyfile(checked(HERE/name,cfg["code"][name]),snap/name)
    for name,src in [("eval.py","ost_f_debias/eval.py"),("data.py","ost_safer/data.py"),
                     ("outages.py","ost_occlusion/model.py")]:
        shutil.copyfile(HERE/src,snap/name)
    write_json(snap/"task_spec.json",dict(title="Feature ablation",primary_metric="xrf_windows",eval_timeout=3600))
    task=dict(features=str(f),sha=checksum(f),models=models,classes=list(CLASSES),windows=cfg["windows_sha256"])
    write_json(snap/"config.json",task)
    write_json(out/"training.json",log)
    return task


def run(folder):
    audits=engine(OST.resolve())
    out=folder/datetime.now().strftime("evaluation_%Y%m%d_%H%M%S_%f")
    snap=out/"snapshot"
    print(out,flush=True)
    snap.mkdir(parents=True)
    task=prepare(folder,snap)
    lock=audits.hashes(snap)
    files={p.name:checksum(p) for p in snap.iterdir()}
    result=audits.evaluate(snap,mode="full",split="validation")
    audits.protect(snap,lock)
    for name,h in files.items():
        checked(snap/name,h)
    checked(task["features"],task["sha"])
    for m in task["models"].values():
        checked(m["weights"],m["sha"])
    require(result["features"]==task["sha"] and result["xrf_windows"]==112,"Output mismatch")
    write_json(out/"inference.json",result)
    write_json(out/"inference_receipt.json",dict(engine=REV,snapshot=files,test_used=False,
                training=checksum(folder/"receipt.json"),script=checksum(Path(__file__)),
                files={p.name:checksum(p) for p in out.iterdir() if p.is_file()}))
    from report_f_debias import report
    report(out)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
