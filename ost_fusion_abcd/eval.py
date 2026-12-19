"""One frozen classifier, 26 validation conditions, paired across all four arms."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data import checked, masks
from model import load, predict
from train_gcn_tcn import classification_metrics


def evaluate(cfg):
    path = checked(cfg["manifest"], cfg["windows"])
    meta = json.loads(path.read_text(encoding="utf8"))
    if meta["test_used"] or meta["classes"] != ["Walking", "Standing", "Sitting"]:
        raise ValueError("Unexpected validation manifest")
    file = checked(path.with_name("validation.npz"), meta["splits"]["validation"]["sha256"])
    with np.load(file, allow_pickle=False) as f:
        x, m, y, people, source = (f[k] for k in ("X", "motion", "y", "subject", "domain"))
    if (x.shape != (5157, 32, 17, 4) or m.shape != (5157, 32, 5) or
            np.bincount(y).tolist() != [1289, 2062, 1806] or len(set(people)) != 9
            or (source=="SAFER").sum() != 1070 or (source=="UP-Fall").sum() != 4087):
        raise ValueError("Wrong fusion cohort")
    net = load(checked(cfg["weights"], cfg["weight_sha"]), cfg, meta["classes"])
    groups = {"Combined": np.ones(len(y), bool), "SAFER": source=="SAFER", "UP-Fall": source=="UP-Fall"}
    subjects = {k:[people == s for s in np.unique(people[use])] for k,use in groups.items()}
    rows, baseline = [], {}
    digest = hashlib.sha256()
    for pct, seed, z, missing in masks(x):
        visibility = np.ascontiguousarray(z[...,3], dtype=np.uint8)
        key = hashlib.sha256(visibility).hexdigest()
        digest.update(key.encode("ascii"))
        pred = predict(net, z, m)
        pred_hash = hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest()
        for name, use in groups.items():
            metrics = classification_metrics(y[use], pred[use])
            f1 = metrics["macro_f1"]
            if not pct:
                baseline[name] = f1
            rows.append(dict(model=cfg["group"], domain=name, extra_pct=pct, seed=seed,
                      total_missing_pct=missing if name=="Combined" else float(100*(1-visibility[use].mean())),
                      accuracy=metrics["accuracy"], macro_f1=f1, f1_drop_pp=100*(baseline[name]-f1),
                      subject_acc=float(np.mean([(pred[s]==y[s]).mean() for s in subjects[name]])),
                      **{k+"_f1":v["f1"] for k,v in metrics["per_class"].items()},
                      mask_sha256=key, prediction_sha256=pred_hash, confusion=metrics["confusion_matrix"]))
    means = [np.mean([r["macro_f1"] for r in rows if r["extra_pct"]==p and r["domain"]=="Combined"])
             for p in range(0,51,10)]
    return dict(mean_level_macro_f1=float(np.mean(means)), rows=rows, mask_sha256=digest.hexdigest(),
                torch=str(torch.__version__), numpy=np.__version__, device=torch.cuda.get_device_name())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full"], required=True)
    parser.add_argument("--split", choices=["validation"], required=True)
    parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(evaluate(json.loads(Path("config.json").read_text(encoding="utf8"))), allow_nan=False))
