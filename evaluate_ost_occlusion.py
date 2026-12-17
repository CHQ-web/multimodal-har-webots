"""Run and verify paired continuous feature outages through Open-ScientistTwo."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil

import numpy as np

from evaluate_ost_modalities import ARMS, validate_training
from real_data import BASE, checksum, table, write_json
from safer_quality import read, require
from replay_ost_safer import ARCHIVE, HERE, OST, REV, TASK, engine

SRC = HERE/"ost_occlusion"
TRAINING = "results/safer_modalities_v1/20261217_015631_252917"
POLICIES = ("zero", "hold", "equal", "adaptive")
SOURCES = ("pose","upper","lower","box","both")


def inputs(root, training, device):
    history = read(root/ARCHIVE/"config.json")
    original = root/"results/safer_training_v2"/Path(history["augmented"]).name
    old = validate_training(original,history,False)
    cfg = validate_training(training,history,True)
    require(all(cfg["code"][k]==v for k,v in old["code"].items()), "Different training code")
    models = {}
    for key in ("E1","E2","E3"):
        folder = (original if key=="E1" else training)/ARMS[key]
        info = read(folder/"metrics.json")
        require(info["model"]==ARMS[key] and not info["test_used"] and
                info["checkpoint_sha256"]==checksum(folder/"best.pth"), "Incorrect model")
        models[key] = dict(group=key, epoch=info["best_epoch"], device=device,
                           weights=str(folder/"best.pth"), weight_sha=info["checkpoint_sha256"],
                           windows=cfg["windows_sha256"],
                           manifest=str(root/"processed/safer_cuda/497ada303735dea1/windows.json"))
    return models, cfg["code"], read(original/"reference/metrics.json")["validation"]


def snapshot(dest, policy, models, code):
    dest.mkdir(parents=True)
    for f in ("baseline_model.py","masked_gcn_tcn.py","safer_modalities.py","train_gcn_tcn.py"):
        require(checksum(HERE/f)==code[f], "Source mismatch: "+f)
        shutil.copyfile(HERE/f,dest/f)
    for f in ("eval.py","model.py","task_spec.json"):
        shutil.copyfile(SRC/f,dest/f)
    shutil.copyfile(TASK/"model.py",dest/"prediction.py")
    shutil.copyfile(TASK/"data.py",dest/"data.py")
    shutil.copyfile(HERE/"ost_modalities/model.py",dest/"loader.py")
    write_json(dest/"config.json",dict(policy=policy, models=models))
    return {f.name:checksum(f) for f in dest.iterdir()}


def check(rows, policy, baseline):
    expected = {(s,p,n) for s in SOURCES for p in ("middle","tail") for n in (4,8,16)}
    require(len(rows)==31 and rows[0]["source"]=="clean" and
            {(r["source"],r["position"],r["frames"]) for r in rows[1:]}==expected, "Grid mismatch")
    if policy!="equal":
        require(rows[0]["confusion"]==baseline["confusion_matrix"],"Clean C replay failed")
    for r in rows:
        cm = np.asarray(r["confusion"])
        require(r["policy"]==policy and cm.sum(1).tolist()==[289,427,354], "Wrong sample support")
        w = np.array([r["w_joint"],r["w_skeleton"],r["w_box"]])
        require(np.all(w>=0) and np.isclose(w.sum(),1), "Invalid fusion weights")


def summarize(out, rows):
    groups = []
    for source in ("all",*SOURCES):
        row = dict(source=source)
        for policy in POLICIES:
            values = [r["macro_f1"] for r in rows if r["policy"]==policy and r["frames"]
                      and source in ("all",r["source"])]
            row[policy] = float(np.mean(values))
        row["hold_vs_zero_pp"] = 100*(row["hold"]-row["zero"])
        row["adaptive_vs_hold_pp"] = 100*(row["adaptive"]-row["hold"])
        row["adaptive_vs_equal_pp"] = 100*(row["adaptive"]-row["equal"])
        groups.append(row)
    table(out/"summary.csv",groups,list(groups[0]))
    table(out/"conditions.csv",rows,[k for k in rows[0] if k!="confusion"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=BASE)
    p.add_argument("--training",type=Path)
    p.add_argument("--ost",type=Path,default=OST)
    p.add_argument("--output",type=Path,default=HERE/"results/ost_occlusion")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a = p.parse_args()
    audits = engine(a.ost.resolve())
    root = a.root.resolve()
    models,code,baseline = inputs(root,(a.training or root/TRAINING).resolve(),a.device)
    out = a.output.resolve()/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output:",out,flush=True)
    metric = audits.load_spec(SRC)["primary_metric"]
    claims, rows, hashes = [], [], set()
    report = ["# Continuous feature outages on SAFER validation", "",
              "Equal mean over 30 outages per policy. The clean control is excluded.", "",
              "| Experiment | Mean Macro-F1 |","| --- | ---: |"]
    for policy in POLICIES:
        dest = out/"snapshots"/policy
        files = snapshot(dest,policy,models,code)
        lock = audits.hashes(dest)
        result = audits.evaluate(dest,mode="full",split="validation")
        audits.protect(dest,lock)
        hashes.add(result["inputs"])
        require(len(hashes)==1,"Input pairing failure")
        check(result["rows"],policy,baseline)
        rows.extend(result["rows"])
        write_json(out/(policy+".json"),result)
        claims.append(dict(label=policy,snapshot="snapshots/"+policy,files=files,
                           model_sha256=files["model.py"],metric=metric,value=result[metric],
                           mode="full",split="validation",extra=False))
        report.append(f"| {policy} | {result[metric]:.9f} |")
        print(f"{policy}: {len(rows)}/124 mean Macro-F1 {result[metric]:.6f}",flush=True)
    summarize(out,rows)
    write_json(out/"claims.json",claims)
    (out/"report.md").write_text("\n".join(report)+"\n",encoding="ascii")
    print("Open-ScientistTwo verifying snapshots ...",flush=True)
    verified = audits.verify_claims(out,out/"claims.json",out/"report.md")
    require(verified==4,"Claim verification incomplete")
    write_json(out/"verification.json",dict(status="PASS", engine_commit=REV, verified_claims=verified,
               split="validation",test_used=False, device=a.device, windows=1070, rows=len(rows),
               paired_input_sha256=hashes.pop(),adapter=checksum(Path(__file__)),
               files={name:checksum(out/name) for name in ("conditions.csv","summary.csv","claims.json",
                                                            "report.md",*(key+".json" for key in POLICIES))}))
    print("PASS",out)


if __name__=="__main__":
    main()
