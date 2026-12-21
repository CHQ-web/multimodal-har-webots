"""Replay frozen SAFER + UP-Fall classifiers on a single, pinned XRF55 cohort."""
from collections import Counter
import csv
from datetime import datetime
from pathlib import Path
import shutil

import numpy as np

from real_data import BASE, CLASSES, checksum, table, write_json
from replay_ost_safer import HERE, OST, REV, engine
from safer_quality import read, require, check_features

RESULTS = BASE / "results"
SOURCE = RESULTS / "sitting_round3"
REFERENCE = RESULTS / "fusion_training_v2/20261218_140812_579127"
ARCHIVE = RESULTS / "fusion_j_seeds_v2/20261218_223658_492330/evaluation_20261218_224637_489277"
SOURCE_SHA = "cf87fcc6a339b4355fbe2992e908ee03ffe88caa632d42f63b34eab8ed94b5e7"
SEEDS = [2026, 3026, 4026, 5026, 6026]
A, J = "GCN_TCN_2026", "J3_2026"


def checked(path, expected):
    require(checksum(Path(path)) == expected, "Changed file " + str(path))
    return Path(path)


def cohort():
    src = checked(SOURCE/"sitting_visual.npz", SOURCE_SHA)
    info = read(SOURCE/"summary.json")
    require(info["hashes"][src.name] == SOURCE_SHA, "Unexpected XRF55 release")
    with np.load(src,allow_pickle=False) as arr:
        d = dict(arr)
    check_features(d["X"], d["motion"])
    require(len(d["X"]) == 112 and (d["y"] == 2).all() and (d["action"] == "Sitting").all()
            and not d["has_lidar"].any() and len(set(d["window_id"])) == 112, "Wrong cohort")
    require(np.all(np.diff(d["grid_ms"],axis=1)==40) and (d["grid_ms"]>=d["source_ms"]).all()
            and all(len(set(f))==19 for f in d["frame"]), "Wrong time base")
    manifest = checked(SOURCE/"windows.csv",info["hashes"]["windows.csv"])
    with manifest.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    hashes = read(checked(SOURCE/"frame_hashes.json",info["hashes"]["frame_hashes.json"]))
    require(len({r["sha"] for r in rows})==len(rows)==112 and
            len(set(d["group"]))==18 and Counter(r["subject"] for r in rows)==info["per_subject"],
            "Repeated take or changed participants")
    seen = set()
    for i,r in enumerate(rows):
        take = r["take"]
        require(r["window_id"]==d["window_id"][i]=="XRF55-"+take and r["role"]=="development_only"
                and take[:2]==r["subject"] and d["group"][i]=="XRF55-S"+r["subject"]
                and take[2:6]=="_37_" and 1<=int(take[-2:])<=14, "Out of scope take")
        h = hashes[take]
        require(len(set(h))==len(h)==32 and not seen.intersection(h), "Shared source frame")
        seen.update(h)
    return d


def prepare(dst,d):
    proof = read(ARCHIVE/"verification.json")
    ref = read(REFERENCE/"verification.json")
    for v in [proof,ref]:
        require(v["status"]=="PASS" and v["engine"]==REV and not v["test_used"],"Unverified weights")
    receipt = read(checked(REFERENCE/"receipt.json",ref["receipt"]))
    def artifact(name):
        return checked(REFERENCE/name,receipt[str(Path(name))])
    cfg = read(artifact("config.json"))
    metrics = read(artifact("reference/metrics.json"))
    weights = artifact("reference/best.pth")
    require(cfg["seed"]==2026 and cfg["joint_dropout"]==0 and metrics["best_epoch"]==29
            and not cfg["test_used"] and not metrics["test_used"], "Unexpected baseline")
    models = {A:dict(group="A", device="cuda", epoch=metrics["best_epoch"],training_seed=cfg["seed"],
                     windows=cfg["windows_sha256"], weights=str(weights),weight_sha=metrics["checkpoint_sha256"])}
    original = ARCHIVE/"snapshot"
    frozen = proof["snapshot"]
    for p in ("baseline_model.py","masked_gcn_tcn.py","reference_loader.py","data.py",
              "history_model.py","gate_model.py","model.py"):
        if p in ("baseline_model.py","masked_gcn_tcn.py"):
            require(frozen[p]==cfg["code"][p],"Different reference implementation")
        shutil.copyfile(checked(original/p,frozen[p]),dst/p)
    js = [c for c in read(checked(original/"config.json",frozen["config.json"])) if c["group"]=="J3"]
    require([c["training_seed"] for c in js]==SEEDS and js[0]["selected"]==6, "Unexpected J3 models")
    for c in js:
        require(c["windows"]==cfg["windows_sha256"] and c["device"]=="cuda" and c["backbone"]=="F",
                "Different training protocol")
        models["J3_"+str(c["training_seed"])]=c
    require(read(checked(js[0]["manifest"],cfg["windows_sha256"]))["classes"]==list(CLASSES),
            "Class order")
    features = dst.parent/"features.npz"
    np.savez(features,X=d["X"],motion=d["motion"])
    config=dict(features=str(features),feature_sha=checksum(features),models=models,
                classes=list(CLASSES),device="cuda",primary=[A,J],source_sha=SOURCE_SHA)
    write_json(dst/"config.json",config)
    write_json(dst/"task_spec.json",dict(title="XRF55 seated prefixes, external development",
               primary_metric="j3_sitting_recall",higher_is_better=True,eval_timeout=300))
    shutil.copyfile(HERE/"ost_xrf_sitting/eval.py",dst/"eval.py")
    return config


def protect(cfg):
    for c in cfg["models"].values():
        checked(c["weights"],c["weight_sha"])
        if c["group"]=="J3":
            for k in ("gate","adapter"):
                checked(c[k],c[k+"_sha"])
    checked(cfg["features"],cfg["feature_sha"])
    checked(SOURCE/"sitting_visual.npz",SOURCE_SHA)


def run():
    audits = engine(OST.resolve())
    d = cohort()
    out = RESULTS/"xrf_sitting_generalization"/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    dst = out/"snapshot"
    dst.mkdir(parents=True)
    print(out,flush=True)
    cfg = prepare(dst,d)
    lock = audits.hashes(dst)
    def files():
        return {f.name:checksum(f) for f in dst.iterdir() if f.is_file()}
    snapshot = files()
    protect(cfg)
    write_json(out/"plan.json",dict(primary=[A,J],sensitivity=SEEDS[1:],engine=REV,
               snapshot=snapshot,windows=112,subjects=18,classes=list(CLASSES),training=False,
               endpoint="argmax class counts and fractions over all 112 Sitting windows",
               split="external development",test_used=False,source_sha=SOURCE_SHA))
    for i in [1,2]:
        print("Open-ScientistTwo full validation",i,flush=True)
        result = audits.evaluate(dst,mode="full",split="validation")
        audits.protect(dst,lock)
        protect(cfg)
        require(snapshot==files() and result["input_sha"]==cfg["feature_sha"],"Changed snapshot")
        require(list(result["outputs"])==list(cfg["models"]), "Incomplete model list")
        for name,r in result["outputs"].items():
            z = np.asarray(r["logits"])
            require(z.shape==(112,3) and np.isfinite(z).all() and z.argmax(1).tolist()==r["pred"],
                    "Inconsistent predictions")
            print(name, np.bincount(r["pred"],minlength=3).tolist(),flush=True)
        write_json(out/f"pass{i}.json",result)
        if i==2:
            require(result==read(out/"pass1.json"),"Replay differs")
    write_json(out/"verification.json",dict(status="PASS",passes=2,engine=REV,
               test_used=False,sha={k:checksum(out/k) for k in ("pass1.json","pass2.json","plan.json")},
               gpu=result["gpu"],torch=result["torch"],script=checksum(Path(__file__))))
    print("PASS",out)


if __name__=="__main__":
    run()
