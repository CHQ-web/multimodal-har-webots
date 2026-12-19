"""Paired joint dropout robustness experiment on the round-two validation set."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import shutil

import numpy as np

from real_data import BASE, checksum, table, write_json
from replay_ost_safer import HERE, OST, REV, engine, summarize, LEVELS
from safer_quality import read, require

AB = BASE / "results/fusion_training_v2/20261218_140812_579127"
TASK = HERE / "ost_fusion_abcd"
DOMAINS = ("Combined", "SAFER", "UP-Fall")


def training_pair(ab, cd):
    configs = []
    for folder, rate in ((ab, 0.), (cd, .4)):
        proof = read(folder / "verification.json")
        require(proof["status"] == "PASS" and proof["verified_claims"] == 2
                and proof["receipt"] == checksum(folder / "receipt.json")
                and proof["engine"] == REV and proof["test_used"] is False, "Training verification")
        for filename, sha in read(folder / "receipt.json").items():
            require(checksum(folder / filename) == sha, "Changed training artifact " + filename)
        cfg = read(folder / "config.json")
        require(cfg["joint_dropout"] == rate and cfg["mode"] == "development"
                and cfg["test_used"] is False, "Unexpected training protocol")
        configs.append(cfg)
    a, c = configs
    for field in a.keys() | c.keys():
        if field not in ("joint_dropout","code"):
            require(a[field] == c[field], "Training mismatch " + field)
    for field in a["code"]:
        if field != "train_fusion_v2.py":
            require(a["code"][field] == c["code"][field], "Inconsistent code " + field)
    histories = []
    rates = {}
    for name in ("reference", "masked"):
        with (cd / name / "training_masks.csv").open(encoding="utf-8-sig") as fp:
            rows = list(csv.DictReader(fp))
        n = read(cd / name / "metrics.json")["epochs_run"]
        require([int(r["epoch"]) for r in rows] == list(range(1,n+1))
                and len({r["mask_sha256"] for r in rows}) == n, "Missing or fixed training masks")
        histories.append(rows)
        rates[name] = sum(int(r["dropped"]) for r in rows)/sum(int(r["visible"]) for r in rows)
    shared = min(map(len, histories))
    require(histories[0][:shared] == histories[1][:shared], "Different C/D orders or masks")
    return dict(paired_training_epochs=shared, observed_dropout=rates)


def snapshot(dest, folder, arm):
    name = "reference" if arm in "AC" else "masked"
    cfg = read(folder / "config.json")
    m = read(folder / name / "metrics.json")
    dest.mkdir(parents=True)
    for f in ("model.py", "data.py"):
        shutil.copyfile(HERE / "ost_safer" / f, dest / f)
    for f in ("eval.py","task_spec.json"):
        shutil.copyfile(TASK / f, dest / f)
    for f in ("baseline_model.py","masked_gcn_tcn.py","train_gcn_tcn.py"):
        require(checksum(HERE / f) == cfg["code"][f], "Network or scorer changed")
        shutil.copyfile(HERE / f, dest / f)
    write_json(dest / "config.json", dict(group=arm, epoch=m["best_epoch"], device="cuda",
        windows=cfg["windows_sha256"], manifest=str(Path(cfg["data"]) / "windows.json"),
        weights=str(folder / name / "best.pth"), weight_sha=m["checkpoint_sha256"]))
    return {p.name:checksum(p) for p in dest.iterdir()}, read(folder/"verification.json")["scores"][name]


def aggregate(rows):
    summary, effects = [], []
    for source in DOMAINS:
        data = [r for r in rows if r["domain"] == source]
        summary.extend(dict(domain=source, **r) for r in summarize(data))
        for pct in LEVELS:
            pairs = [r for r in data if r["extra_pct"] == pct]
            differences = []
            for seed in range(2026, 2031 if pct else 2027):
                obs = [r for r in pairs if r["seed"] == seed]
                require(len({r["mask_sha256"] for r in obs}) == 1, "Mask mismatch")
                by_arm = {r["model"]:r["macro_f1"]*100 for r in obs}
                a,b,c,d = (by_arm[k] for k in "ABCD")
                differences.append(dict(C_minus_A=c-a, D_minus_B=d-b, B_minus_A=b-a,
                                        D_minus_C=d-c, interaction=(d-b)-(c-a)))
            row = dict(domain=source, extra_pct=pct, n=len(differences))
            for k in differences[0]:
                values = [r[k] for r in differences]
                row[k+"_pp"] = float(np.mean(values))
                row[k+"_sd_pp"] = float(np.std(values, ddof=1)) if pct else 0.
            effects.append(row)
    return summary, effects


def experiment(ab, cd):
    audits = engine(OST.resolve())
    stats = training_pair(ab, cd)
    out = BASE / "results/fusion_abcd_v2" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output", out, flush=True)
    write_json(out/"config.json", dict(ab=str(ab), cd=str(cd), split="validation", test_used=False,
            seed=2026, repeats=5, extra_pct=list(LEVELS), **stats))
    claims, records, digests = [], [], set()
    report = ["# Fusion validation", "", "| Experiment | Mean Macro-F1 |", "| --- | ---: |"]
    for arm in "ABCD":
        dest = out / "snapshots" / arm
        files, expected = snapshot(dest, ab if arm in "AB" else cd, arm)
        lock = audits.hashes(dest)
        result = audits.evaluate(dest, mode="full", split="validation")
        audits.protect(dest, lock)
        write_json(out / (arm+"_metrics.json"), result)
        digests.add(result["mask_sha256"])
        require(len(digests) == 1 and len(result["rows"]) == 78, "Conditions mismatch")
        for r in result["rows"]:
            require(r["model"] == arm, "Model mismatch")
            if not r["extra_pct"]:
                target = expected if r["domain"] == "Combined" else expected["by_domain"][r["domain"]]
                require(r["prediction_sha256"] == expected["prediction_sha256"]
                        and r["confusion"] == target["confusion_matrix"]
                        and r["macro_f1"] == target["macro_f1"], "Original predictions changed")
        records.extend(result["rows"])
        val = result["mean_level_macro_f1"]
        claims.append(dict(label=arm, snapshot="snapshots/"+arm, files=files, model_sha256=files["model.py"],
                           metric="mean_level_macro_f1", value=val, mode="full", split="validation", extra=False))
        report.append(f"| {arm} | {val:.9f} |")
        print(arm, len(records)//3, "/104 mean Macro-F1", val, flush=True)
    summary, effects = aggregate(records)
    for name, rows in (("runs",records), ("summary",summary), ("paired_effects",effects)):
        table(out/(name+".csv"), rows, list(rows[0]))
    write_json(out / "claims.json", claims)
    (out / "report.md").write_text("\n".join(report)+"\n", encoding="ascii")
    print("Verifying all four claims", flush=True)
    n = audits.verify_claims(out, out/"claims.json", out/"report.md")
    require(n == 4, "Incomplete verification")
    write_json(out / "verification.json", dict(status="PASS", verified_claims=n, test_used=False,
        split="validation", conditions=104, mask_sha256=digests.pop(), engine=REV, **stats,
        script=checksum(Path(__file__)), files={p.name:checksum(p) for p in out.iterdir() if p.is_file()}))
    print("Verified", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cd", type=Path)
    parser.add_argument("--ab", type=Path, default=AB)
    args = parser.parse_args()
    experiment(args.ab.resolve(), args.cd.resolve())
