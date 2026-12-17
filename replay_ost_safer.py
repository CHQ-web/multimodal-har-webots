"""Offline Open-ScientistTwo adapter for the 2026-12-16 SAFER validation experiment."""
import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from real_data import BASE, checksum, table, write_json
from safer_quality import read, require

HERE = Path(__file__).resolve().parent
TASK = HERE / "ost_safer"
OST = HERE.parent / "tools/open-scientisttwo"
REV = "a557155315c6c364a5b163fafa68bcf30494b7b9"
ARCHIVE = "results/safer_abcd_v2/20261216_170454_626623"
LEVELS = range(0, 51, 10)
MEASURES = ("total_missing_pct", "accuracy", "macro_f1", "f1_drop_pp", "subject_acc",
            "Walking_f1", "Standing_f1", "Sitting_f1")


def engine(path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()
    require(git("rev-parse", "HEAD") == REV and not git("status", "--porcelain", "--", "open_scientisttwo"),
            "Expected a clean Open-ScientistTwo checkout at " + REV)
    sys.path.insert(0, str(path))
    from open_scientisttwo import audits
    require(Path(audits.__file__).resolve().parent == path/"open_scientisttwo", "Wrong engine")
    return audits


def snapshot(dest, root, history, arm, device):
    model = "reference" if arm in "AC" else "masked"
    augmented = arm in "CD"
    training = Path(history["augmented" if augmented else "run"])
    folder = root/"results"/training.parent.name/training.name
    cfg = read(folder/"config.json")
    receipt = read(folder/"receipt.json")
    require(checksum(folder/"config.json") == receipt["config.json"]
            and cfg["windows_sha256"] == history["windows"] and cfg["mode"] == "development"
            and not cfg["test_used"] and cfg["batch_size"] == 32
            and cfg.get("joint_dropout", 0) == (.4 if augmented else 0), "Wrong training config")
    weights = folder/model/"best.pth"
    require(checksum(weights) == history["weights"][arm], "Wrong checkpoint " + arm)
    dest.mkdir(parents=True)
    for f in ("model.py", "data.py", "eval.py", "task_spec.json", "baseline_paper.md"):
        shutil.copyfile(TASK/f, dest/f)
    for f in ("baseline_model.py", "masked_gcn_tcn.py", "train_gcn_tcn.py"):
        require(checksum(HERE/f) == cfg["code"][f], "Changed model or metric source: " + f)
        shutil.copyfile(HERE/f, dest/f)
    manifest = root/"processed/safer_cuda/497ada303735dea1/windows.json"
    write_json(dest/"config.json", dict(group=arm, epoch=read(folder/model/"metrics.json")["best_epoch"],
                manifest=str(manifest), windows=history["windows"], weights=str(weights),
                weight_sha=history["weights"][arm], device=device))
    return {f.name: checksum(f) for f in dest.iterdir() if f.is_file()}


def summarize(rows, arms="ABCD"):
    result = []
    for p in LEVELS:
        for arm in arms:
            group = [r for r in rows if r["model"] == arm and r["extra_pct"] == p]
            require(sorted(r["seed"] for r in group) == list(range(2026,2031 if p else 2027)),
                    "Missing or duplicated permutation")
            row = dict(extra_pct=p, model=arm, n=len(group))
            for k in MEASURES:
                values = [r[k] for r in group]
                row[k] = float(np.mean(values))
                row[k+"_sd"] = float(np.std(values, ddof=1)) if p else 0.
            result.append(row)
    return result


def compare(path, new, keys, atol):
    def index(rows):
        records = {}
        for row in rows:
            key = tuple(str(row[k]) for k in keys)
            require(key not in records, "Duplicate result " + str(key))
            records[key] = row
        return records
    with path.open(encoding="utf-8-sig", newline="") as f:
        original = index(csv.DictReader(f))
    current = index(new)
    require(current.keys() == original.keys(), "Different conditions in " + path.name)
    errors = []
    for key, row in current.items():
        old = original[key]
        require(row.keys() == old.keys(), "Column mismatch")
        for k in row.keys() - set(keys):
            delta = abs(float(row[k]) - float(old[k]))
            require(math.isfinite(delta) and delta <= atol, f"{key} {k}: {row[k]} vs {old[k]}")
            errors.append(delta)
    return dict(rows=len(new), numeric_cells=len(errors), max_abs_error=max(errors))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--ost", type=Path, default=OST)
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    p.add_argument("--output", type=Path, default=HERE/"results/ost_safer")
    a = p.parse_args()
    audits = engine(a.ost.resolve())
    root = a.root.resolve()
    archive = root/ARCHIVE
    h = read(archive/"config.json")
    require((h["split"], h["seed"], h["repeats"], h["windows_count"]) == ("validation",2026,5,1070)
            and h["script"] == checksum(HERE/"safer_missing_ablation.py"), "Unexpected reference protocol")
    spec = audits.load_spec(TASK)
    metric = spec["primary_metric"]
    out = a.output.resolve()/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output:", out, flush=True)
    records, claims, masks = [], [], set()
    report = ["# SAFER validation replay", "", "Equal mean of six level Macro-F1 scores.", "",
              "| Experiment | Mean Macro-F1 |", "| --- | ---: |"]
    for arm in "ABCD":
        dest = out/"snapshots"/arm
        files = snapshot(dest, root, h, arm, a.device)
        lock = audits.hashes(dest)
        result = audits.evaluate(dest, mode="full", split="validation")
        audits.protect(dest, lock)
        require(len(result["rows"]) == 26 and all(r["model"] == arm for r in result["rows"]), "Invalid arm")
        masks.add(result["mask_sha256"])
        require(len(masks) == 1, "Unpaired masks")
        records.extend(result["rows"])
        write_json(out/(arm+"_metrics.json"), result)
        claims.append(dict(label=arm, snapshot="snapshots/"+arm, files=files, model_sha256=files["model.py"],
                           metric=metric, value=result[metric], mode="full", split="validation", extra=False))
        report.append(f"| {arm} | {result[metric]:.9f} |")
        print(f"{arm}: {len(records)}/104, mean Macro-F1={result[metric]:.6f}", flush=True)
    records.sort(key=lambda r: (r["extra_pct"],r["seed"],r["model"]))
    summary = summarize(records)
    checks = {}
    for name, rows, keys in [("runs.csv",records,("model","extra_pct","seed")),
                             ("summary.csv",summary,("model","extra_pct"))]:
        table(out/name, rows, list(rows[0]))
        checks[name] = compare(archive/name, rows, keys, spec["metric_atol"])
        print(name, checks[name], flush=True)
    write_json(out/"claims.json", claims)
    (out/"report.md").write_text("\n".join(report)+"\n", encoding="ascii")
    print("Replaying four snapshots with Open-ScientistTwo verify_claims ...", flush=True)
    n = audits.verify_claims(out, out/"claims.json", out/"report.md")
    require(n == 4, "Incomplete claims")
    write_json(out/"verification.json", dict(status="PASS", engine_commit=REV, checks=checks,
               verified_claims=n, mask_sha256=masks.pop(), split="validation", test_used=False,
               device=result["device"], torch=result["torch"], numpy=result["numpy"],
               adapter=checksum(Path(__file__)), reference={f:checksum(archive/f)
                   for f in ("config.json","runs.csv","summary.csv")}))
    print("PASS: four claims and all reference metrics verified.", flush=True)


if __name__ == "__main__":
    main()
