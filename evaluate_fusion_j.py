"""Validate the original I and four matched variants twice using local Open-ScientistTwo."""
import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from real_data import BASE, checksum, table, write_json
from replay_ost_safer import HERE, OST, REV, engine
from safer_quality import read, require
from train_fusion_j import PRIOR, COUNTS, verify_parent
from verify_fusion_training import check_selection

ARMS = ("I","Iplus","J1","J2","J3")
DOMAINS = ("Combined","SAFER","UP-Fall")


def prepare(src,dst):
    _,gate,parent = verify_parent()
    cfg = read(src/"config.json")
    require(cfg["engine"]==REV and not cfg["test_used"] and cfg["counts"]==COUNTS
            and cfg["gate_sha"]==checksum(gate) and cfg["epochs"]==12, "Wrong protocol")
    for f,h in read(src/"receipt.json").items():
        require(checksum(src/f)==h, "Changed training artifact "+f)
    with (src/"training_masks.csv").open(encoding="utf-8-sig") as fp:
        masks = list(csv.DictReader(fp))
    require(len(masks)==len(set(r["mask_sha256"] for r in masks))==12 and
            all(sum(int(r[k]) for k in cfg["corruption"]["equiprobable"])==40003 for r in masks),
            "Missing masks")
    seed = next(c for c in read(PRIOR/"claims.json") if c["label"]=="I_outage")
    ref = PRIOR/seed["snapshot"]
    dst.mkdir()
    for name,h in seed["files"].items():
        require(checksum(ref/name)==h,"Changed input "+name)
        if name not in ("config.json","eval.py","task_spec.json"):
            shutil.copyfile(ref/name,dst/("gate_model.py" if name=="model.py" else name))
    for name in ("model.py","eval.py"):
        shutil.copyfile(HERE/"ost_fusion_j"/name,dst/name)
    require(checksum(dst/"model.py")==cfg["code"]["ost_fusion_j/model.py"],"Changed decay code")
    spec = read(ref/"task_spec.json")
    write_json(dst/"task_spec.json",dict(spec,title="Joint memory validation",primary_metric="J3_outage"))
    configs,metrics = {"I":read(ref/"config.json")},{"I":parent}
    for arm,count in COUNTS.items():
        root = src/arm
        m = read(root/"metrics.json")
        require(m["arm"]==arm and m["trainable_parameters"]==count and m["base_unchanged"] and
                not m["test_used"] and m["gate_unchanged"]==(arm in ("J1","J2"))
                and checksum(root/"best.pth")==m["checkpoint_sha256"], "Training mismatch "+arm)
        if count:
            check_selection(root,cfg,m,40003)
        else:
            require(m["best_epoch"]==m["optimizer_steps"]==0,"J1 must be fixed")
        metrics[arm] = m
        configs[arm] = dict(configs["I"],group=arm,adapter=str(root/"best.pth"),
                            adapter_sha=m["checkpoint_sha256"],selected=m["best_epoch"])
    write_json(dst/"config.json",configs)
    return metrics


def check(result,metrics):
    rows = result["rows"]
    require(len(rows)==990,"Expected 66 x 5 x 3 records")
    for i in range(0,len(rows),15):
        group = rows[i:i+15]
        require(len({tuple(r[k] for k in ("kind","source","position","frames","extra_pct","seed","input_sha256"))
                     for r in group})==1, "Non-paired inputs")
        for j,arm in enumerate(ARMS):
            trio = group[j*3:j*3+3]
            require(tuple(r["domain"] for r in trio)==DOMAINS and all(r["model"]==arm for r in trio),"Order")
            cms = [np.asarray(r["confusion"]) for r in trio]
            require(np.array_equal(cms[0],cms[1]+cms[2]),"Domain totals")
            for n,r,c in zip((5157,1070,4087),trio,cms):
                require(c.sum()==n and abs(c.trace()/n-r["accuracy"])<1e-12 and
                        abs(np.mean(2*np.diag(c)/(c.sum(1)+c.sum(0)))-r["macro_f1"])<1e-12,"Bad scores")
            a = trio[0]
            if a["frames"]==0 or a["extra_pct"]==0:
                require(a["prediction_sha256"]==metrics[arm]["prediction_sha256"] and
                        a["confusion"]==metrics[arm]["validation"]["confusion_matrix"],"Clean mismatch "+arm)
    for kind in ("outage","random"):
        original = read(PRIOR/("I_"+kind+".json"))["rows"]
        replay = [r for r in rows if r["model"]=="I" and r["kind"]==kind]
        keys = ("domain","extra_pct","seed") if kind=="random" else ("domain","source","position","frames")
        require(len(original)==len(replay)==(78 if kind=="random" else 93),"Incomplete I replay")
        for x,y in zip(original,replay):
            require(all(x[k]==y[k] for k in (*keys,"prediction_sha256","confusion","macro_f1")) and
                    x.get("mask_sha256",x.get("input_sha256"))==y["input_sha256"],"I replay mismatch "+str(keys))


def run(src):
    audits = engine(OST.resolve())
    out = BASE/"results/fusion_ij_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    dst = out/"snapshot"
    metrics = prepare(src,dst)
    write_json(out/"config.json",dict(engine=REV,training=str(src),prior=str(PRIOR),test_used=False,
               receipt=checksum(src/"receipt.json"),script=checksum(Path(__file__))))
    lock = audits.hashes(dst)
    hashes = {f.name:checksum(f) for f in dst.iterdir()}
    for i in range(2):
        print("Validation pass",i+1,flush=True)
        result = audits.evaluate(dst,mode="full",split="validation")
        audits.protect(dst,lock)
        require(hashes=={f.name:checksum(f) for f in dst.iterdir()},"Snapshot changed")
        if i==0:
            write_json(out/"results.json",result)
            check(result,metrics)
            print(result["means"],flush=True)
            table(out/"scores.csv",result["rows"],list(result["rows"][0]))
        else:
            require(result==read(out/"results.json"),"Full replay differs")
    write_json(out/"verification.json",dict(status="PASS",engine=REV,passes=2,split="validation",
               test_used=False,archived_I_matches=57,records=len(result["rows"]),snapshot=hashes,
               files={f.name:checksum(f) for f in out.iterdir() if f.is_file()}))
    print("Verified",out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training",type=Path)
    run(p.parse_args().training.resolve())
