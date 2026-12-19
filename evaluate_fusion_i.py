"""Reproduce frozen E/F/G/H conditions using the trained I gate."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import shutil
import numpy as np

from evaluate_fusion_efgh import DOMAINS, METRICS, archive, validate
from real_data import BASE, checksum, table, write_json
from replay_ost_safer import HERE, OST, REV, engine, summarize
from safer_quality import read, require
from verify_fusion_training import check_selection

ARMS = "EFGHI"


def check_training(root):
    for name,h in read(root/"receipt.json").items():
        require(checksum(root/name)==h,"Training artifact changed "+name)
    cfg,m = read(root/"config.json"),read(root/"metrics.json")
    require(cfg["model"]=="I" and cfg["backbone"]=="F" and not cfg["test_used"]
            and cfg["engine"]==REV and m["base_unchanged"] and m["trainable_parameters"]==418
            and m["checkpoint_sha256"]==checksum(root/"best.pth"),"Unexpected training run")
    require(checksum(Path(cfg["weights"]))==cfg["weight_sha"] and
            checksum(Path(cfg["data"])/"windows.json")==cfg["windows_sha256"],"Base or cohort changed")
    check_selection(root,cfg,m,40003)
    with (root/"training_masks.csv").open(encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    require(len(rows)==len(set(r["mask_sha256"] for r in rows))==m["epochs_run"] and
            all(sum(int(r[k]) for k in cfg["corruption"]["equiprobable"])==40003 for r in rows),
            "Training perturbation history incomplete")
    return cfg,m


def snapshot(root,dst,src,claim,cfg,m):
    dst.mkdir(parents=True)
    for f,h in claim["files"].items():
        require(checksum(src/f)==h,"Changed H snapshot "+f)
        if f!="config.json":
            shutil.copyfile(src/f,dst/("history_model.py" if f=="model.py" else f))
    for f in ("train_gcn_tcn.py","baseline_model.py","masked_gcn_tcn.py"):
        require(checksum(dst/f)==cfg["code"][f],"Model version changed")
    require(checksum(dst/"history_model.py")==cfg["code"]["ost_fusion_gh/model.py"],"Changed history")
    source = HERE/"ost_fusion_i/model.py"
    require(checksum(source)==cfg["code"]["ost_fusion_i/model.py"],"Changed gating code")
    shutil.copyfile(source,dst/"model.py")
    model = read(src/"config.json")
    require(model["weight_sha"]==cfg["weight_sha"] and model["windows"]==cfg["windows_sha256"],
            "Input mismatch")
    write_json(dst/"config.json",dict(model,group="I",gate=str(root/"best.pth"),
               gate_sha=m["checkpoint_sha256"],gate_epoch=m["best_epoch"]))
    return {p.name:checksum(p) for p in dst.iterdir()}


def compare(kind,controls,result,m):
    records = validate(kind,controls)
    random = kind=="random"
    fields = ("domain","extra_pct","seed","mask_sha256") if random else (
              "domain","source","position","frames","input_sha256")
    rows = result["rows"]
    require([tuple(r[k] for k in fields) for r in rows]==
            [tuple(r[k] for k in fields) for r in controls["F"]["rows"]],"Unpaired validation data")
    require(rows[0]["prediction_sha256"]==m["prediction_sha256"] and
            rows[0]["confusion"]==m["validation"]["confusion_matrix"],"Wrong clean predictions")
    for i in range(0,len(rows),3):
        group = rows[i:i+3]
        cms = [np.array(r["confusion"]) for r in group]
        require(np.array_equal(cms[0],cms[1]+cms[2]),"Source totals")
        for r,c,n in zip(group,cms,(5157,1070,4087)):
            require(r["model"]=="I" and c.sum()==n and abs(c.trace()/n-r["accuracy"])<1e-12
                    and abs(np.mean(2*np.diag(c)/(c.sum(1)+c.sum(0)))-r["macro_f1"])<1e-12,
                    "Metric mismatch")
    scores = ([r["macro_f1"] for r in summarize(rows[::3],"I")] if random
              else [r["macro_f1"] for r in rows[::3] if r["frames"]])
    require(abs(np.mean(scores)-result[METRICS[kind]])<1e-12,"Incorrect mean")
    return records+rows


def run(root):
    audits = engine(OST.resolve())
    cfg,m = check_training(root)
    prior = Path(cfg["prior"])
    ancestor = Path(read(prior/"config.json")["parent"])
    archive(ancestor)
    proof = read(prior/"verification.json")
    require(proof["status"]=="PASS" and proof["verified_claims"]==4 and not proof["test_used"]
            and proof["parent_receipt"]==checksum(ancestor/"verification.json"),"Invalid controls")
    for f,digest in proof["files"].items():
        require(checksum(prior/f)==digest,"Changed controls "+f)
    refs = {c["label"]:c for c in read(prior/"claims.json")}
    out = BASE/"results/fusion_efghi_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    write_json(out/"config.json",dict(training=str(root),prior=str(prior),split="validation",test_used=False,
               backbone="F",training_receipt=checksum(root/"receipt.json"),prior_receipt=checksum(prior/"verification.json")))
    claims = []
    lines = ["# Learned gate validation", "", "| Experiment | Mean Macro-F1 |","| --- | ---: |"]
    for kind,metric in METRICS.items():
        controls = {a:read((ancestor if a in "EF" else prior)/(a+"_"+kind+".json")) for a in "EFGH"}
        ref = refs["H_"+kind]
        label = "I_"+kind
        dest = out/"snapshots"/label
        files = snapshot(root,dest,prior/ref["snapshot"],ref,cfg,m)
        lock = audits.hashes(dest)
        result = audits.evaluate(dest,mode="full",split="validation")
        audits.protect(dest,lock)
        write_json(out/(label+".json"),result)
        data = compare(kind,controls,result,m)
        table(out/(kind+".csv"),data,list(data[0]))
        if kind=="random":
            means = [dict(domain=d,**r) for d in DOMAINS for r in
                     summarize([x for x in data if x["domain"]==d],ARMS)]
            table(out/"random_summary.csv",means,list(means[0]))
        val = result[metric]
        claims.append(dict(label=label,snapshot="snapshots/"+label,files=files,
                 model_sha256=files["model.py"],mode="full",split="validation",extra=False,
                 metric=metric,value=val))
        lines.append(f"| {label} | {val:.9f} |")
        print(label,val,flush=True)
    write_json(out/"claims.json",claims)
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="ascii")
    print("Replaying I",flush=True)
    n = audits.verify_claims(out,out/"claims.json",out/"report.md")
    require(n==2,"Incomplete replay")
    write_json(out/"verification.json",dict(status="PASS",engine=REV,verified_claims=n,test_used=False,
               split="validation",reused_evaluations=228,new_evaluations=57,script=checksum(Path(__file__)),
               files={p.name:checksum(p) for p in out.iterdir() if p.is_file()}))
    print("Verified",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training",type=Path)
    run(parser.parse_args().training.resolve())
