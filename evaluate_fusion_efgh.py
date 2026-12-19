"""Compare history and reliability gates to the frozen E/F development controls."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil

import numpy as np

from ost_fusion_gh.model import HALF_LIFE
from real_data import BASE, checksum, table, write_json
from replay_ost_safer import HERE, OST, REV, engine, summarize
from safer_quality import read, require

PRIOR = BASE / "results/fusion_acef_v2/20261218_144512_012703"
TASK = HERE / "ost_fusion_gh"
METRICS = dict(outage="outage_macro_f1",random="mean_level_macro_f1")
DOMAINS = ("Combined","SAFER","UP-Fall")
ARMS = "EFGH"


def archive(parent):
    proof = read(parent/"verification.json")
    require(proof["verified_claims"]==4 and proof["status"]=="PASS" and not proof["test_used"]
            and proof["engine"]==REV and proof["split"]=="validation","Unverified E/F archive")
    for f,h in proof["files"].items():
        require(checksum(parent/f)==h,"Archive changed "+f)
    training = Path(read(parent/"config.json")["training"])
    require(checksum(training/"receipt.json")==proof["training_receipt"],"Training receipt changed")
    claims = {r["label"]:r for r in read(parent/"claims.json")}
    for label,claim in claims.items():
        old = parent / claim["snapshot"]
        for file,digest in claim["files"].items():
            require(checksum(old/file)==digest,"Snapshot changed "+file)
        cfg = read(old/"config.json")
        require(cfg["group"]==label[0] and cfg["weight_sha"]==checksum(Path(cfg["weights"]))==
                checksum(training/label[0]/"best.pth"),"Wrong checkpoint")
        require(checksum(Path(cfg["manifest"]))==cfg["windows"] and
                abs(read(parent/(label+".json"))[claim["metric"]]-claim["value"]) < 1e-12,"Archive mismatch")
    return claims


def snapshot(dest,old,arm):
    dest.mkdir(parents=True)
    for f in old.iterdir():
        if f.is_file() and f.name not in ("model.py","config.json"):
            shutil.copyfile(f,dest/f.name)
    shutil.copyfile(TASK/"model.py",dest/"model.py")
    write_json(dest/"config.json",dict(read(old/"config.json"),group=arm,backbone="F",half_life=HALF_LIFE))
    return {f.name:checksum(f) for f in dest.iterdir() if f.is_file()}


def validate(kind,results):
    random = kind=="random"
    fields = ("domain","extra_pct","seed","mask_sha256") if random else (
              "domain","source","position","frames","input_sha256")
    all_rows,keys = [],None
    for arm in ARMS:
        rows = results[arm]["rows"]
        inputs = [tuple(r[k] for k in fields) for r in rows]
        if keys is None:
            keys = inputs
        require(inputs==keys and len(set(inputs))==len(rows)==(78 if random else 93)
                and all(r["model"]==arm for r in rows),"Unpaired inputs "+arm)
        for i in range(0,len(rows),3):
            group = rows[i:i+3]
            require(tuple(r["domain"] for r in group)==DOMAINS,"Wrong source order")
            matrices = [np.asarray(r["confusion"]) for r in group]
            require(np.array_equal(matrices[0],matrices[1]+matrices[2]),"Domain totals")
            for r,c,n in zip(group,matrices,(5157,1070,4087)):
                require(c.sum()==n and abs(c.trace()/n-r["accuracy"])<1e-12 and
                        abs(np.mean(2*np.diag(c)/(c.sum(0)+c.sum(1)))-r["macro_f1"])<1e-12,"Score mismatch")
        if random:
            means = [r["macro_f1"] for r in summarize(rows[::3],arm)]
        else:
            means = [r["macro_f1"] for r in rows[::3] if r["frames"]]
        require(len(means)==(6 if random else 30) and
                abs(np.mean(means)-results[arm][METRICS[kind]])<1e-12,"Wrong aggregate")
        all_rows.extend(rows)
    return all_rows


def run(parent):
    audits = engine(OST.resolve())
    prior = archive(parent)
    out = BASE/"results/fusion_efgh_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    write_json(out/"config.json",dict(parent=str(parent),test_used=False,split="validation",half_life=HALF_LIFE,
               training=read(parent/"config.json")["training"],backbone="F",mode="inference_only"))
    lines = ["# Frozen G/H validation replay","","| Experiment | Mean Macro-F1 |","| --- | ---: |"]
    claims,clean = [],{}
    for kind,metric in METRICS.items():
        results = {arm:read(parent/(arm+"_"+kind+".json")) for arm in "EF"}
        old = parent/prior["F_"+kind]["snapshot"]
        for arm in "GH":
            label = arm+"_"+kind
            dest = out/"snapshots"/label
            hashes = snapshot(dest,old,arm)
            lock = audits.hashes(dest)
            result = results[arm] = audits.evaluate(dest,mode="full",split="validation")
            audits.protect(dest,lock)
            write_json(out/(label+".json"),result)
            score = result[metric]
            claims.append(dict(label=label,snapshot="snapshots/"+label,files=hashes,
                        model_sha256=hashes["model.py"],mode="full",split="validation",
                        extra=False,metric=metric,value=score))
            lines.append(f"| {label} | {score:.9f} |")
            print(label,score,flush=True)
        for arm in ARMS:
            r = results[arm]["rows"][0]
            require(r.get("frames",r.get("extra_pct"))==0 and
                    clean.setdefault(arm,r["prediction_sha256"])==r["prediction_sha256"],"Baseline prediction mismatch")
        records = validate(kind,results)
        table(out/(kind+".csv"),records,list(records[0]))
        if kind=="random":
            summary = [dict(domain=d,**r) for d in DOMAINS
                       for r in summarize([s for s in records if s["domain"]==d],ARMS)]
            table(out/"random_summary.csv",summary,list(summary[0]))
    write_json(out/"claims.json",claims)
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="ascii")
    print("Verifying four G/H scores",flush=True)
    count = audits.verify_claims(out,out/"claims.json",out/"report.md")
    require(count==4,"Incomplete replay")
    write_json(out/"verification.json",dict(status="PASS",engine=REV,verified_claims=count,
               split="validation",test_used=False,new_evaluations=114,reused_evaluations=114,
               clean_predictions=clean,script=checksum(Path(__file__)),parent_receipt=checksum(parent/"verification.json"),
               files={p.name:checksum(p) for p in out.iterdir() if p.is_file()}))
    print("Verified",out,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous",type=Path,default=PRIOR)
    run(parser.parse_args().previous.resolve())
