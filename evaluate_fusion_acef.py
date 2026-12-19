"""Match E/F to verified A/C snapshots on random and contiguous feature loss."""
import argparse
import csv
import hashlib
from datetime import datetime
from pathlib import Path
import shutil

import numpy as np

from evaluate_fusion_abcd import DOMAINS, training_pair
from evaluate_fusion_occlusion import check_arm
from real_data import BASE, CLASSES, checksum, table, write_json
from replay_ost_safer import HERE, REV, OST, engine, summarize, LEVELS
from safer_quality import read, require
from verify_fusion_training import check_selection

PREVIOUS = dict(random=BASE/"results/fusion_abcd_v2/20261218_142325_928634",
                outage=BASE/"results/fusion_occlusion_v2/20261218_143327_869330")
METRIC = dict(random="mean_level_macro_f1", outage="outage_macro_f1")
ARMS = "ACEF"


def rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check_run(folder):
    cfg = read(folder/"config.json")
    for f,sha in read(folder/"receipt.json").items():
        require(checksum(folder/f)==sha, "Changed training file " + f)
    ab, cd = Path(cfg["ab"]), Path(cfg["cd"])
    training_pair(ab,cd)
    original = read(ab/"config.json")
    for k in original.keys()-{"code","models"}:
        require(cfg[k]==original[k], "Unequal training parameter " + k)
    require(cfg["arms"]==["E","F"] and cfg["models"]==["reference"]
            and cfg["test_used"] is False and cfg["engine"]==REV,"Wrong training run")
    for name in ("train_gcn_tcn.py","train_safer_gcn_tcn.py","baseline_model.py","masked_gcn_tcn.py"):
        require(cfg["code"][name]==original["code"][name],"Changed base: "+name)
    data = Path(cfg["data"])
    require(checksum(data/"windows.json")==cfg["windows_sha256"],"Manifest changed")
    n = read(data/"windows.json")["splits"]["train"]["samples"]
    traces, info, expected = {}, {}, {}
    for arm in "EF":
        root = folder/arm
        m = read(root/"metrics.json")
        check_selection(root,cfg,m,n)
        trace = traces[arm] = rows(root/"training_masks.csv")
        require([int(r["epoch"]) for r in trace]==list(range(1,m["epochs_run"]+1))
                and len(set(r["mask_sha256"] for r in trace))==len(trace),"Training masks")
        def total(key):
            return sum(int(r[key]) for r in trace)
        info[arm] = dict(epochs=len(trace),best=m["best_epoch"],training_seconds=m["training_seconds"],
                    dropped=total("dropped")/total("visible"),block=total("block_joints")/total("visible"),
                    block_windows=total("block_windows")/(n*len(trace)))
        predictions = rows(root/"validation_predictions.csv")
        ids = np.array([CLASSES.index(r["prediction"]) for r in predictions],dtype="<i8")
        require(len(ids)==5157 and m["model"]=="reference" and not m["test_used"]
                and m["checkpoint_sha256"]==checksum(root/"best.pth"),"Wrong weights")
        expected[arm] = dict(**m["validation"], by_domain=m["by_domain"],
                            prediction_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
    prior = rows(cd/"reference/training_masks.csv")
    for t in traces.values():
        require(all(a["order_sha256"]==b["order_sha256"] for a,b in zip(prior,t)),"Unmatched C order")
    for e,f in zip(traces["E"],traces["F"]):
        require(e["order_sha256"]==f["order_sha256"] and e["proposal_sha256"]==f["proposal_sha256"]
                and int(e["dropped"])==int(e["block_joints"]) and int(f["dropped"])>int(f["block_joints"]),
                "Unpaired block proposals or invalid dropout")
    info["paired_epochs"] = min(map(len,traces.values()))
    return cfg, info, expected


def archived(kind, cfg):
    src = PREVIOUS[kind]
    proof = read(src/"verification.json")
    require(proof["status"]=="PASS" and proof["verified_claims"]==4 and proof["test_used"] is False
            and proof["engine"]==REV and proof["split"]=="validation","Unverified archive")
    for file in ("claims.json","A_metrics.json","C_metrics.json"):
        require(checksum(src/file)==proof["files"][file],"Changed archive "+file)
    claims = {x["label"]:x for x in read(src/"claims.json")}
    results = {}
    for arm,run in (("A",cfg["ab"]),("C",cfg["cd"])):
        snapshot = src/claims[arm]["snapshot"]
        for f,h in claims[arm]["files"].items():
            require(checksum(snapshot/f)==h, "Changed archived snapshot")
        original = read(snapshot/"config.json")
        require(original["group"]==arm and original["weight_sha"]==checksum(Path(run)/"reference/best.pth")
                and original["windows"]==cfg["windows_sha256"],"Wrong baseline")
        results[arm] = read(src/(arm+"_metrics.json"))
        require(abs(results[arm][METRIC[kind]]-claims[arm]["value"])<1e-12, "Baseline score changed")
    return src/claims["A"]["snapshot"],results


def snapshot(dest, old, folder, arm, cfg):
    dest.mkdir(parents=True)
    for f in old.iterdir():
        if f.is_file() and f.name not in ("model.py","config.json"):
            shutil.copyfile(f,dest/f.name)
    shutil.copyfile(old/"model.py",dest/"reference_loader.py")
    shutil.copyfile(HERE/"ost_fusion_acef/model.py",dest/"model.py")
    for f in ("train_gcn_tcn.py","baseline_model.py","masked_gcn_tcn.py"):
        require(checksum(dest/f)==cfg["code"][f],"Architecture mismatch")
    m = read(folder/arm/"metrics.json")
    write_json(dest/"config.json",dict(read(old/"config.json"),group=arm,epoch=m["best_epoch"],
               weights=str(folder/arm/"best.pth"),weight_sha=m["checkpoint_sha256"]))
    return {f.name:checksum(f) for f in dest.iterdir() if f.is_file()}


def matched(kind, results):
    fields = ("domain","extra_pct","seed","mask_sha256") if kind=="random" else (
              "domain","source","position","frames","input_sha256")
    keys, records = None,[]
    for arm in ARMS:
        data = results[arm]["rows"]
        inputs = [tuple(r[k] for k in fields) for r in data]
        if keys is None:
            keys = inputs
        require(len(data)==(78 if kind=="random" else 93) and inputs==keys
                and all(r["model"]==arm for r in data),"Mismatched conditions "+arm)
        for r in data:
            c = np.array(r["confusion"])
            require(abs(np.mean(2*np.diag(c)/(c.sum(0)+c.sum(1)))-r["macro_f1"])<1e-12,
                    "Macro-F1 mismatch")
        records.extend(data)
    return records


def run(folder):
    audits = engine(OST.resolve())
    cfg,info,expected = check_run(folder)
    out = BASE/"results/fusion_acef_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    write_json(out/"config.json",dict(training=str(folder),data=cfg["data"],training_stats=info,
              archives={k:str(v) for k,v in PREVIOUS.items()},test_used=False,split="validation"))
    claims, clean, data_by_kind = [],{},{}
    lines = ["# E/F robustness replay","","Random = six equally weighted levels. Outage = 30 outages.",
             "", "| Experiment | Mean Macro-F1 |","| --- | ---: |"]
    for kind in ("outage","random"):
        old,results = archived(kind,cfg)
        for arm in "EF":
            label = arm+"_"+kind
            dest = out/"snapshots"/label
            files = snapshot(dest,old,folder,arm,cfg)
            lock = audits.hashes(dest)
            result = results[arm] = audits.evaluate(dest,mode="full",split="validation")
            audits.protect(dest,lock)
            write_json(out/(label+".json"),result)
            if kind=="outage":
                check_arm(result,arm,expected[arm])
            metric = METRIC[kind]
            value = result[metric]
            claims.append(dict(label=label,snapshot="snapshots/"+label,files=files,model_sha256=files["model.py"],
                               mode="full",split="validation",extra=False,metric=metric,value=value))
            lines.append(f"| {label} | {value:.9f} |")
            print(label,value,flush=True)
        for arm in ARMS:
            first = results[arm]["rows"][0]
            require(first.get("extra_pct",first.get("frames"))==0 and first["domain"]=="Combined"
                    and clean.setdefault(arm,first["prediction_sha256"])==first["prediction_sha256"],
                    "Clean predictions differ")
        records = matched(kind,results)
        data_by_kind[kind] = records
        table(out/(kind+".csv"),records,list(records[0]))
    summary = [dict(domain=d,**r) for d in DOMAINS
               for r in summarize([q for q in data_by_kind["random"] if q["domain"]==d], ARMS)]
    table(out/"random_summary.csv",summary,list(summary[0]))
    write_json(out/"claims.json",claims)
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="ascii")
    print("Replaying E/F snapshots",flush=True)
    n = audits.verify_claims(out,out/"claims.json",out/"report.md")
    require(n==4,"Incomplete replay")
    write_json(out/"verification.json",dict(status="PASS",engine=REV,verified_claims=n,test_used=False,
               split="validation",new_evaluations=114,reused_evaluations=114,clean_predictions=clean,
               training_receipt=checksum(folder/"receipt.json"),script=checksum(Path(__file__)),
               files={p.name:checksum(p) for p in out.iterdir() if p.is_file()}))
    print("Verified",out,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    run(parser.parse_args().folder.resolve())
