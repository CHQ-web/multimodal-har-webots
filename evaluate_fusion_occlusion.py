"""Open-ScientistTwo evaluation of round-two A/B/C/D, without imputation."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil

import numpy as np

from evaluate_fusion_abcd import DOMAINS, training_pair
from ost_occlusion.model import grid, SOURCES
from real_data import BASE, checksum, table, write_json
from replay_ost_safer import HERE, OST, REV, engine
from safer_quality import read, require

PREVIOUS = BASE / "results/fusion_abcd_v2/20261218_142325_928634"
TASK = HERE / "ost_fusion_occlusion"


def make_snapshot(dest, parent, claim):
    old = parent / claim["snapshot"]
    dest.mkdir(parents=True)
    for f in ("model.py","data.py","config.json","train_gcn_tcn.py","masked_gcn_tcn.py","baseline_model.py"):
        require(checksum(old/f) == claim["files"][f], "Changed original snapshot " + f)
        shutil.copyfile(old/f, dest/f)
    for f in ("eval.py","task_spec.json"):
        shutil.copyfile(TASK/f, dest/f)
    shutil.copyfile(HERE/"ost_occlusion/model.py", dest/"outages.py")
    return {p.name:checksum(p) for p in dest.iterdir()}


def check_arm(result, arm, expected):
    rows = result["rows"]
    require(len(rows)==93 and all(r["model"] == arm for r in rows), "Wrong arm or row count")
    for name in DOMAINS:
        data = [r for r in rows if r["domain"]==name]
        require([(r["source"],r["position"],r["frames"]) for r in data] == list(grid()),
                "Missing or duplicate outage")
        clean = data[0]
        target = expected if name=="Combined" else expected["by_domain"][name]
        require(clean["prediction_sha256"] == expected["prediction_sha256"]
                and clean["confusion"] == target["confusion_matrix"]
                and clean["macro_f1"] == target["macro_f1"], "Changed clean evaluation")
        for row in data:
            cm = np.asarray(row["confusion"])
            f1 = 2*np.diag(cm)/(cm.sum(0)+cm.sum(1))
            require(cm.sum()==row["windows"] and abs(cm.trace()/cm.sum()-row["accuracy"])<1e-12
                    and abs(f1.mean()-row["macro_f1"])<1e-12, "Inconsistent confusion matrix")
    for k in range(0,len(rows),3):
        require(np.array_equal(rows[k]["confusion"], np.array(rows[k+1]["confusion"])+rows[k+2]["confusion"]),
                "Combined confusion mismatch")
    scores = [r["macro_f1"] for r in rows if r["domain"]=="Combined" and r["frames"]]
    require(len(scores)==30 and abs(np.mean(scores)-result["outage_macro_f1"])<1e-12, "Wrong primary mean")


def summarize(rows):
    summary, effects = [], []
    for domain in DOMAINS:
        data = [r for r in rows if r["domain"]==domain]
        for arm in "ABCD":
            arm_rows = [r for r in data if r["model"]==arm]
            clean = next(r["macro_f1"] for r in arm_rows if not r["frames"])
            for source in ("all", *SOURCES):
                use = [r for r in arm_rows if r["frames"] and source in ("all",r["source"])]
                worst = min(use,key=lambda r:r["macro_f1"])
                stats = {key:float(np.mean([r[key] for r in use])) for key in
                         ("macro_f1","accuracy","subject_accuracy","Walking_f1","Standing_f1","Sitting_f1")}
                summary.append(dict(domain=domain, model=arm, source=source, n=len(use), clean=clean,
                        **stats, drop_pp=100*(clean-stats["macro_f1"]), worst=worst["macro_f1"],
                        worst_source=worst["source"], worst_position=worst["position"], worst_frames=worst["frames"]))
        for src,pos,n in grid():
            part = [r for r in data if (r["source"],r["position"],r["frames"])==(src,pos,n)]
            require(len(part)==4 and {r["model"] for r in part}==set("ABCD")
                    and len({r["input_sha256"] for r in part})==1, "Unequal input or missing arm")
            by_arm = {r["model"]:r["macro_f1"] for r in part}
            a,b,c,d = (by_arm[k]*100 for k in "ABCD")
            effects.append(dict(domain=domain,source=src,position=pos,frames=n,**by_arm,
                     C_minus_A_pp=c-a,D_minus_B_pp=d-b,B_minus_A_pp=b-a,D_minus_C_pp=d-c,
                     interaction_pp=(d-b)-(c-a)))
    return summary, effects


def run(parent):
    audits = engine(OST.resolve())
    proof = read(parent/"verification.json")
    require(proof["status"]=="PASS" and proof["verified_claims"]==4 and not proof["test_used"]
            and proof["engine"]==REV, "Expected verified ABCD snapshots")
    for f in ("claims.json","config.json"):
        require(checksum(parent/f)==proof["files"][f], "Changed previous experiment")
    prior = read(parent/"config.json")
    ab, cd = (Path(prior[k]) for k in ("ab","cd"))
    pair = training_pair(ab,cd)
    original = {r["label"]:r for r in read(parent/"claims.json")}
    out = BASE / "results/fusion_occlusion_v2" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    write_json(out/"config.json", dict(previous=str(parent),ab=str(ab),cd=str(cd),split="validation",
               test_used=False, protocol="zero", fps=25, grid=list(grid()), **pair))
    records, claims, inputs = [], [], set()
    lines = ["# Round two validation outages", "", "| Experiment | Mean outage Macro-F1 |", "| --- | ---: |"]
    for arm in "ABCD":
        dest = out / "snapshots" / arm
        files = make_snapshot(dest,parent,original[arm])
        run_dir, name = (ab if arm in "AB" else cd), ("reference" if arm in "AC" else "masked")
        cfg = read(dest/"config.json")
        require(cfg["group"]==arm and cfg["weight_sha"]==checksum(run_dir/name/"best.pth")
                and cfg["windows"]==read(run_dir/"config.json")["windows_sha256"], "Wrong weights or data")
        lock = audits.hashes(dest)
        result = audits.evaluate(dest, mode="full", split="validation")
        audits.protect(dest,lock)
        check_arm(result,arm,read(run_dir/"verification.json")["scores"][name])
        inputs.add(result["inputs"])
        require(len(inputs)==1, "Mismatched feature arrays")
        write_json(out/(arm+"_metrics.json"),result)
        records.extend(result["rows"])
        value = result["outage_macro_f1"]
        claims.append(dict(label=arm,snapshot="snapshots/"+arm,files=files,model_sha256=files["model.py"],
                mode="full",split="validation",extra=False,metric="outage_macro_f1",value=value))
        lines.append(f"| {arm} | {value:.9f} |")
        print(arm,len(records)//3,"/ 124",value,flush=True)
    summary, effects = summarize(records)
    for file, rows in (("conditions",records),("summary",summary),("paired_effects",effects)):
        table(out/(file+".csv"), rows, list(rows[0]))
    write_json(out/"claims.json",claims)
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="ascii")
    print("Replaying four snapshots",flush=True)
    n = audits.verify_claims(out,out/"claims.json",out/"report.md")
    require(n==4,"Incomplete verification")
    write_json(out/"verification.json",dict(status="PASS",verified_claims=n,engine=REV,test_used=False,
               split="validation",conditions=124,clean_reproduced=4,inputs_sha256=inputs.pop(),
               script=checksum(Path(__file__)),files={p.name:checksum(p) for p in out.iterdir() if p.is_file()}))
    print("Verified",out,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous",type=Path,default=PREVIOUS)
    run(parser.parse_args().previous.resolve())
