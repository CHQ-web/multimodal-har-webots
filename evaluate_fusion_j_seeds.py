"""Build a validation-only Open-ScientistTwo snapshot and replay all 15 selected adapters."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import shutil

import numpy as np

from real_data import checksum, table, write_json
from replay_ost_safer import HERE, OST, REV, engine
from safer_quality import read, require
from train_fusion_j_seeds import EVALUATION, MODELS, REFERENCE, SEEDS, plan, reference
from verify_fusion_training import check_selection

DOMAINS = ("Combined","SAFER","UP-Fall")


def audit_training(root, seeds=SEEDS):
    base = reference()
    require(read(root/"plan.json")==plan(base),"Unexpected experimental plan")
    configs, metrics, receipts = [], {}, {}
    used_orders, used_masks = set(),set()
    archived = read(EVALUATION/"snapshot/config.json")
    for seed in seeds:
        folder = REFERENCE if seed==SEEDS[0] else root/str(seed)
        receipts[str(seed)] = checksum(folder/"receipt.json")
        for name,h in read(folder/"receipt.json").items():
            require(checksum(folder/name)==h, "Changed file "+name)
        cfg = read(folder/"config.json")
        require(cfg==dict(base,seed=seed),"Non-seed change")
        with (folder/"training_masks.csv").open(encoding="utf-8-sig") as f:
            masks = list(csv.DictReader(f))
        require(len(masks)==cfg["epochs"],"Missing training masks")
        for i,r in enumerate(masks,1):
            require(int(r["epoch"])==i and r["mask_sha256"] not in used_masks
                    and r["order_sha256"] not in used_orders
                    and sum(int(r[k]) for k in cfg["corruption"]["equiprobable"])==40003,"Mask reuse or gap")
            used_orders.add(r["order_sha256"])
            used_masks.add(r["mask_sha256"])
        for arm in MODELS:
            path = folder/arm
            m = read(path/"metrics.json")
            require(not m["test_used"] and m["base_unchanged"] and m["gate_unchanged"]==(arm=="J2")
                    and m["arm"]==arm and m["trainable_parameters"]==cfg["counts"][arm]
                    and m["checkpoint_sha256"]==checksum(path/"best.pth"), "Training mismatch")
            check_selection(path,cfg,m,40003)
            configs.append(dict(archived[arm],adapter=str(path/"best.pth"),training_seed=seed,
                           adapter_sha=m["checkpoint_sha256"],selected=m["best_epoch"]))
            metrics[seed,arm] = m
    return configs,metrics,receipts


def snapshot(dst,configs):
    dst.mkdir()
    src = EVALUATION/"snapshot"
    for f,h in read(EVALUATION/"verification.json")["snapshot"].items():
        require(checksum(src/f)==h,"Changed reference "+f)
        if f!="config.json":
            shutil.copyfile(src/f,dst/("protocol.py" if f=="eval.py" else f))
    write_json(dst/"config.json",configs)
    shutil.copyfile(HERE/"ost_fusion_j/seed_eval.py",dst/"eval.py")
    return {f.name:checksum(f) for f in dst.iterdir()}


def validate(result,metrics):
    ref = read(EVALUATION/"results.json")["rows"]
    rows = result["rows"]
    require(len(rows)==198*len(metrics), "Missing evaluations")
    for (seed,arm),met in metrics.items():
        arm_rows = [r for r in rows if r["training_seed"]==seed and r["model"]==arm]
        original = [r for r in ref if r["model"]==arm]
        require(len(arm_rows)==len(original)==198,"Missing arm")
        for r,old in zip(arm_rows,original):
            require(all(r[k]==old[k] for k in ("domain","kind","source","position","frames",
                    "extra_pct","seed","input_sha256")),"Input mismatch")
            if seed==SEEDS[0]:
                require(r==dict(old,training_seed=seed),"2026 replay mismatch")
            if r["frames"]==0 or r["extra_pct"]==0:
                require(r["prediction_sha256"]==met["prediction_sha256"],"Best checkpoint mismatch")
        for i in range(0,198,3):
            group = arm_rows[i:i+3]
            cms = [np.array(r["confusion"]) for r in group]
            require(tuple(r["domain"] for r in group)==DOMAINS and
                    np.array_equal(cms[0],cms[1]+cms[2]),"Wrong domain sum")
            for r,c,n in zip(group,cms,(5157,1070,4087)):
                require(c.sum()==n and abs(c.trace()/n-r["accuracy"])<1e-12 and
                        abs(np.mean(2*np.diag(c)/(c.sum(0)+c.sum(1)))-r["macro_f1"])<1e-12,
                        "Invalid metric")


def run(root):
    audits = engine(OST.resolve())
    configs,metrics,receipts = audit_training(root)
    out = root/("evaluation_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    print("Output",out,flush=True)
    dst = out/"snapshot"
    hashes = snapshot(dst,configs)
    lock = audits.hashes(dst)
    for i in range(2):
        print("Open-ScientistTwo validation",i+1,flush=True)
        result = audits.evaluate(dst,mode="full",split="validation",timeout=1800)
        audits.protect(dst,lock)
        require(hashes=={p.name:checksum(p) for p in dst.iterdir()},"Changed snapshot")
        validate(result,metrics)
        if i==0:
            write_json(out/"results.json",result)
            table(out/"scores.csv",result["rows"],list(result["rows"][0]))
            print("J3 average",result["J3_outage"],flush=True)
        else:
            require(read(out/"results.json")==result,"Repeat evaluation changed")
    write_json(out/"verification.json",dict(engine=REV,status="PASS",passes=2,test_used=False,
        rows=len(result["rows"]),snapshot=hashes,training=receipts,plan=checksum(root/"plan.json"),
        driver=checksum(Path(__file__)),files={p.name:checksum(p) for p in out.iterdir() if p.is_file()}))
    print("Verified",out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root.resolve())
