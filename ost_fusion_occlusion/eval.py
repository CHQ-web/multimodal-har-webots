"""Replay one round-two classifier on clean input and 30 matched feature outages."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full"], required=True)
    parser.add_argument("--split", choices=["validation"], required=True)
    parser.parse_args()
    import numpy as np
    import torch
    from data import checked
    from model import load, predict
    from outages import grid, outage
    from train_gcn_tcn import classification_metrics

    torch.set_num_threads(1)
    cfg = json.loads(Path("config.json").read_text(encoding="utf8"))
    path = checked(cfg["manifest"], cfg["windows"])
    meta = json.loads(path.read_text(encoding="utf8"))
    if (meta["test_used"] or meta["classes"] != ["Walking", "Standing", "Sitting"]
            or meta["fps"] != 25 or meta["window_frames"] != 32):
        raise ValueError("Unexpected manifest")
    src = checked(path.with_name("validation.npz"), meta["splits"]["validation"]["sha256"])
    with np.load(src, allow_pickle=False) as f:
        x, m, y, domain, people = (f[k] for k in ("X", "motion", "y", "domain", "subject"))
    if (x.shape != (5157,32,17,4) or m.shape != (5157,32,5) or len(set(people)) != 9
            or np.bincount(y).tolist() != [1289,2062,1806] or (domain=="SAFER").sum() != 1070
            or (domain=="UP-Fall").sum() != 4087):
        raise ValueError("Wrong validation cohort")
    net = load(checked(cfg["weights"], cfg["weight_sha"]), cfg, meta["classes"])
    groups = {"Combined":np.ones(len(y),bool), "SAFER":domain=="SAFER", "UP-Fall":domain=="UP-Fall"}
    subjects = {name:[people==s for s in np.unique(people[mask])] for name,mask in groups.items()}
    rows, baseline, inputs = [], {}, hashlib.sha256()
    for source, pos, frames in grid():
        z, b, start = outage(x, m, source, pos, frames)
        h = hashlib.sha256(z)
        h.update(b)
        inputs.update(h.digest())
        pred = predict(net, z, b)
        pred_sha = hashlib.sha256(pred.astype("<i8").tobytes()).hexdigest()
        for name, use in groups.items():
            score = classification_metrics(y[use], pred[use])
            if not frames:
                baseline[name] = score["macro_f1"]
            rows.append(dict(model=cfg["group"], domain=name, source=source, position=pos,
                        frames=frames, start=start, duration_ms=40*frames, windows=int(use.sum()),
                        accuracy=score["accuracy"], macro_f1=score["macro_f1"],
                        drop_pp=100*(baseline[name]-score["macro_f1"]),
                        subject_accuracy=float(np.mean([(pred[s]==y[s]).mean() for s in subjects[name]])),
                        **{k+"_f1":v["f1"] for k,v in score["per_class"].items()},
                        missing_joint_pct=float(100*(1-z[...,3][use].mean(dtype=float))),
                        missing_box_pct=float(100*(1-b[...,4][use].mean(dtype=float))),
                        input_sha256=h.hexdigest(), prediction_sha256=pred_sha,
                        confusion=score["confusion_matrix"]))
    overall = [r["macro_f1"] for r in rows if r["domain"]=="Combined" and r["frames"]]
    print(json.dumps(dict(rows=rows, inputs=inputs.hexdigest(), outage_macro_f1=float(np.mean(overall)),
                         torch=str(torch.__version__), device=torch.cuda.get_device_name()), allow_nan=False))


if __name__ == "__main__":
    main()
