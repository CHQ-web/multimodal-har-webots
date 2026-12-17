"""Compare the C reference against its size-matched GCN-LSTM control."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from real_data import BASE, checksum, table, write_json
from safer_quality import read, require
from replay_ost_safer import ARCHIVE, HERE, OST, REV, TASK, engine
from ost_occlusion.model import grid

SRC = HERE/"ost_temporal"
NAMES = ("reference","gcn_lstm")


def archives(root,training):
    h = read(root/ARCHIVE/"config.json")
    base = root/"results/safer_training_v2"/Path(h["augmented"]).name
    configs, metrics = {}, {}
    for name, folder in zip(NAMES,(base,training)):
        hashes = {k.replace("\\","/"):v for k,v in read(folder/"receipt.json").items()}
        for f in ("config.json",name+"/best.pth",name+"/metrics.json"):
            require(checksum(folder/f)==hashes[f],"Changed artifact: "+f)
        cfg = configs[name] = read(folder/"config.json")
        m = metrics[name] = read(folder/name/"metrics.json")
        require(cfg["windows_sha256"]==h["windows"] and not cfg["test_used"] and not m["test_used"]
                and cfg["mode"]=="development" and cfg["joint_dropout"]==.4 and cfg["batch_size"]==32
                and m["model"]==name and m["checkpoint_sha256"]==hashes[name+"/best.pth"], "Wrong arm")
    require(configs["gcn_lstm"]["reference_c_sha256"]==metrics["reference"]["checkpoint_sha256"]
            == h["weights"]["C"], "Wrong C model")
    for field in ("seed","lr","weight_decay","optimizer","criterion","selection","patience","epochs","deterministic_cudnn"):
        require(configs["reference"][field]==configs["gcn_lstm"][field],field+" differs")
    require(all(configs["gcn_lstm"]["code"][f]==v for f,v in configs["reference"]["code"].items()),
            "Training code mismatch")
    return base,configs["gcn_lstm"],metrics


def check(rows, info):
    expected = {("clean","", "",0,0,0)}
    expected.update(("random","","",0,p,s) for p in range(10,51,10) for s in range(2026,2031))
    expected.update((method,src,pos,n,0,0) for src,pos,n in grid() if n for method in ("zero","hold"))
    actual = {(r["condition"],r["source"],r["position"],r["frames"],r["pct"],r["seed"]) for r in rows}
    require(actual==expected and len(rows)==len(expected)==86, "Wrong validation grid")
    require(rows[0]["cm"]==info["validation"]["confusion_matrix"], "Best epoch replay mismatch")
    require(all(np.asarray(r["cm"]).sum(1).tolist()==[289,427,354] for r in rows), "Wrong class support")


def historical(rows, root, previous):
    with (root/ARCHIVE/"runs.csv").open(encoding="utf-8-sig") as f:
        prior = {(int(r["extra_pct"]),int(r["seed"])):r for r in csv.DictReader(f) if r["model"]=="C"}
    with (previous/"conditions.csv").open(encoding="utf-8-sig") as f:
        gaps = {(r["policy"],r["source"],r["position"],int(r["frames"])):r for r in csv.DictReader(f)}
    for r in rows:
        if r["condition"] in ("clean","random"):
            ref = prior[r["pct"],r["seed"] or 2026]
        else:
            ref = gaps[r["condition"],r["source"],r["position"],r["frames"]]
        for key in ("accuracy","macro_f1","Walking_f1","Standing_f1","Sitting_f1"):
            require(abs(float(ref[key])-r[key])<=1e-12,"Historical TCN mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training",type=Path,required=True)
    p.add_argument("--root",type=Path,default=BASE)
    p.add_argument("--ost",type=Path,default=OST)
    p.add_argument("--previous",type=Path,default=HERE/"results/ost_occlusion/20261217_021124_726469")
    p.add_argument("--output",type=Path,default=HERE/"results/ost_temporal")
    args = p.parse_args()
    audits = engine(args.ost.resolve())
    root, training = args.root.resolve(),args.training.resolve()
    base,cfg,metrics = archives(root,training)
    require(checksum(args.previous/"conditions.csv")==read(args.previous/"verification.json")["files"]["conditions.csv"],
            "Incorrect historical occlusion results")
    out = args.output.resolve()/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output:",out,flush=True)
    claims, rows, digests, summary = [],[],set(),[]
    report = ["# SAFER validation", "", "| Experiment | Clean Macro-F1 |","| --- | ---: |"]
    for name,folder in zip(NAMES,(base,training)):
        dest = out/"snapshots"/name
        dest.mkdir(parents=True)
        for f in ("baseline_model.py","masked_gcn_tcn.py","safer_lstm.py","train_gcn_tcn.py"):
            require(checksum(HERE/f)==cfg["code"][f],"Source changed: "+f)
            shutil.copyfile(HERE/f,dest/f)
        for src in (TASK/"model.py",TASK/"data.py",SRC/"eval.py",SRC/"task_spec.json"):
            shutil.copyfile(src,dest/src.name)
        shutil.copyfile(HERE/"ost_occlusion/model.py",dest/"outages.py")
        info = metrics[name]
        write_json(dest/"config.json",dict(model=name,weights=str(folder/name/"best.pth"),
                    weight_sha=info["checkpoint_sha256"],windows=cfg["windows_sha256"],
                    manifest=str(root/"processed/safer_cuda/497ada303735dea1/windows.json"),
                    epoch=info["best_epoch"],device="cuda"))
        lock = audits.hashes(dest)
        data = audits.evaluate(dest,mode="full",split="validation")
        audits.protect(dest,lock)
        digests.add(data["inputs"])
        require(len(digests)==1 and data["parameters"]==info["parameters"],"Unpaired inputs or wrong size")
        check(data["rows"],info)
        if name=="reference":
            historical(data["rows"],root,args.previous)
        raw = json.dumps(data,allow_nan=False,sort_keys=True).encode()
        (dest/"expected.sha256").write_text(hashlib.sha256(raw).hexdigest(),encoding="ascii")
        files = {f.name:checksum(f) for f in dest.iterdir() if f.is_file()}
        claims.append(dict(label=name,snapshot="snapshots/"+name,files=files,model_sha256=files["model.py"],
                           mode="full",split="validation",extra=False,metric="clean_macro_f1",value=data["clean_macro_f1"]))
        write_json(out/(name+".json"),data)
        rows.extend(data["rows"])
        r = dict(model=name,parameters=info["parameters"],epoch=info["best_epoch"])
        for cond in ("clean","random","zero","hold"):
            r[cond] = float(np.mean([v["macro_f1"] for v in data["rows"] if v["condition"]==cond]))
        summary.append(r)
        report.append(f"| {name} | {r['clean']:.9f} |")
        print(r,flush=True)
    table(out/"conditions.csv",rows,[k for k in rows[0] if k!="cm"])
    table(out/"summary.csv",summary,list(summary[0]))
    write_json(out/"claims.json",claims)
    (out/"report.md").write_text("\n".join(report)+"\n",encoding="ascii")
    print("Verifying clean scores and full output hashes ...",flush=True)
    n = audits.verify_claims(out,out/"claims.json",out/"report.md")
    require(n==2,"Incomplete verification")
    write_json(out/"verification.json",dict(status="PASS",engine_commit=REV,split="validation",test_used=False,
               verified_claims=n,paired_inputs_sha256=digests.pop(),rows=len(rows),historical_tcn_rows=86,
               files={f.name:checksum(f) for f in out.iterdir() if f.is_file()}))
    print("PASS",out)


if __name__=="__main__":
    main()
