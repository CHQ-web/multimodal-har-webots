"""Open-ScientistTwo checkpoint replay and report verification for fusion v2."""
import argparse
import csv
import hashlib
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from real_data import checksum, write_json, CLASSES
from replay_ost_safer import engine, HERE, REV, OST
from safer_quality import read, require


def check_selection(folder, cfg, metrics, n):
    with (folder / "history.csv").open(encoding="utf-8-sig") as f:
        history = list(csv.DictReader(f))
    best = max(history, key=lambda r: (float(r["validation_macro_f1"]), -float(r["validation_loss"])))
    require(len(history) == metrics["epochs_run"] and int(best["epoch"]) == metrics["best_epoch"]
            and float(best["validation_macro_f1"]) == metrics["validation"]["macro_f1"]
            and (len(history) == cfg["epochs"] or len(history)-int(best["epoch"]) == cfg["patience"])
            and metrics["optimizer_steps"] == len(history)*((n+cfg["batch_size"]-1)//cfg["batch_size"]),
            "Selection, early stop or step count mismatch")


def verify(out):
    audits = engine(OST.resolve())
    cfg = read(out / "config.json")
    require(cfg["engine"] == REV and cfg["test_used"] is False
            and cfg["models"] == ["reference", "masked"], "Wrong experiment")
    for name, digest in read(out / "receipt.json").items():
        require(checksum(out / name) == digest, "Changed file " + name)
    meta = read(Path(cfg["data"]) / "windows.json")
    audit = out / "audit" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    claims, scores = [], {}
    lines = ["# Fusion validation replay", "", "| Experiment | Macro-F1 |", "| --- | ---: |"]
    for name, arm in zip(cfg["models"], "CD" if cfg["joint_dropout"] else "AB"):
        folder, dst = out / name, audit / name
        dst.mkdir(parents=True)
        m = read(folder / "metrics.json")
        check_selection(folder, cfg, m, meta["splits"]["train"]["samples"])
        for file in ("baseline_model.py", "masked_gcn_tcn.py", "train_gcn_tcn.py"):
            require(checksum(HERE / file) == cfg["code"][file], "Changed network or scorer")
            shutil.copyfile(HERE / file, dst / file)
        for file in ("eval.py", "task_spec.json"):
            shutil.copyfile(HERE / "ost_fusion_training" / file, dst / file)
        shutil.copyfile(HERE / "ost_safer/model.py", dst / "model.py")
        write_json(dst / "config.json", dict(data=cfg["data"], windows=cfg["windows_sha256"],
                   weights=str(folder / "best.pth"), weight_sha=m["checkpoint_sha256"],
                   epoch=m["best_epoch"], group=arm, device="cuda"))
        lock = audits.hashes(dst)
        hashes = {f.name:checksum(f) for f in dst.iterdir() if f.is_file()}
        result = audits.evaluate(dst, mode="full", split="validation")
        audits.protect(dst, lock)
        with (folder / "validation_predictions.csv").open(encoding="utf-8-sig") as f:
            ids = np.array([CLASSES.index(r["prediction"]) for r in csv.DictReader(f)], dtype="<i8")
        require(len(ids) == meta["splits"]["validation"]["samples"]
                and hashlib.sha256(ids.tobytes()).hexdigest() == result["prediction_sha256"]
                and result["by_domain"] == m["by_domain"]
                and all(result[k] == v for k, v in m["validation"].items() if k != "loss"),
                "Validation prediction or metric mismatch")
        scores[name] = result
        value = result["macro_f1"]
        lines.append(f"| {name} | {value:.9f} |")
        claims.append(dict(label=name, snapshot=name, files=hashes, model_sha256=hashes["model.py"],
                           mode="full", split="validation", extra=False, metric="macro_f1", value=value))
        print("Replayed", name, value, flush=True)
    write_json(audit / "claims.json", claims)
    (audit / "report.md").write_text("\n".join(lines)+"\n", encoding="ascii")
    count = audits.verify_claims(audit, audit / "claims.json", audit / "report.md")
    require(count == 2, "Missing verified claims")
    write_json(out / "verification.json", dict(status="PASS", engine=REV, verified_claims=count,
               test_used=False, audit=str(audit.relative_to(out)), receipt=checksum(out / "receipt.json"),
               scores=scores))
    print("Verified", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    verify(parser.parse_args().run.resolve())
