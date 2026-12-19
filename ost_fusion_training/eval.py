"""Replay one selected model, checking global, dataset and subject results."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from model import load, predict
from train_gcn_tcn import classification_metrics, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["full"], required=True)
    p.add_argument("--split", choices=["validation"], required=True)
    p.parse_args()
    cfg = json.loads(Path("config.json").read_text(encoding="utf8"))
    root = Path(cfg["data"])
    manifest = root / "windows.json"
    if sha256(manifest) != cfg["windows"] or sha256(Path(cfg["weights"])) != cfg["weight_sha"]:
        raise ValueError("Changed weights or data manifest")
    meta = json.loads(manifest.read_text(encoding="utf8"))
    path = root / "validation.npz"
    if meta["test_used"] or sha256(path) != meta["splits"]["validation"]["sha256"]:
        raise ValueError("Unexpected validation set")
    net = load(cfg["weights"], cfg, meta["classes"])
    with np.load(path, allow_pickle=False) as f:
        pred = predict(net, f["X"], f["motion"])
        y, domain, subject = f["y"], f["domain"], f["subject"]
    scores = classification_metrics(y, pred)
    scores["prediction_sha256"] = hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest()
    scores["by_domain"] = {}
    for name in ("SAFER", "UP-Fall"):
        use = domain == name
        scores["by_domain"][name] = classification_metrics(y[use], pred[use])
    scores["mean_subject_accuracy"] = float(np.mean([
        (y[subject == s] == pred[subject == s]).mean() for s in np.unique(subject)]))
    print(json.dumps(scores, allow_nan=False))


if __name__ == "__main__":
    main()
