"""Open-ScientistTwo evaluation contract, validation only."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation"], required=True)
    parser.add_argument("--mode", choices=["full"], required=True)
    parser.parse_args()
    import numpy as np
    import torch
    from data import checked, masks, validation
    from model import load, predict
    from train_gcn_tcn import classification_metrics

    cfg = json.loads(Path("config.json").read_text(encoding="utf8"))
    x, motion, y, people, classes = validation(cfg)
    net = load(checked(cfg["weights"], cfg["weight_sha"]), cfg, classes)
    subjects = [people == p for p in sorted(set(people))]
    rows, mask_hash = [], hashlib.sha256()
    for pct, seed, z, missing in masks(x):
        mask_hash.update(z[..., 3].tobytes())
        pred = predict(net, z, motion)
        metrics = classification_metrics(y, pred)
        f1 = metrics["macro_f1"]
        if pct == 0:
            base = f1
        rows.append(dict(extra_pct=pct, seed=seed, model=cfg["group"], total_missing_pct=missing,
                         accuracy=metrics["accuracy"], macro_f1=f1, f1_drop_pp=100*(base-f1),
                         subject_acc=float(np.mean([(pred[s] == y[s]).mean() for s in subjects])),
                         **{c+"_f1": metrics["per_class"][c]["f1"] for c in classes}))
    levels = [np.mean([r["macro_f1"] for r in rows if r["extra_pct"] == p]) for p in range(0,51,10)]
    print(json.dumps(dict(mean_level_macro_f1=float(np.mean(levels)), rows=rows,
                          mask_sha256=mask_hash.hexdigest(), torch=str(torch.__version__),
                          device=torch.cuda.get_device_name() if cfg["device"] == "cuda" else "cpu",
                          numpy=np.__version__), allow_nan=False))


if __name__ == "__main__":
    main()
