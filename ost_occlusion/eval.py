"""One Open-ScientistTwo validation snapshot per recovery policy."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=("full",))
    p.add_argument("--split", required=True, choices=("validation",))
    p.parse_args()
    import numpy as np
    from data import checked, validation
    from loader import load
    from model import grid, outage, classify
    from train_gcn_tcn import classification_metrics

    cfg = json.loads(Path("config.json").read_text(encoding="utf8"))
    policy = cfg["policy"]
    x, m, y, people, classes = validation(cfg["models"]["E1"])
    if not (m[...,4] == 1).all():
        raise ValueError("Expected observed validation boxes before perturbation")
    nets = {key:load(checked(item["weights"], item["weight_sha"]),item,classes)
            for key,item in cfg["models"].items()}
    rows, digest = [], hashlib.sha256()
    subjects = [people == pid for pid in sorted(set(people))]
    for source, pos, length in grid():
        z, b, start = outage(x,m,source,pos,length)
        digest.update(z.tobytes())
        digest.update(b.tobytes())
        pred, w = classify(nets, policy, z, b)
        scores = classification_metrics(y,pred)
        if not length:
            clean = scores["macro_f1"]
        rows.append(dict(policy=policy, source=source, position=pos, frames=length, start=start,
                         duration_ms=length*40, accuracy=scores["accuracy"], macro_f1=scores["macro_f1"],
                         drop_pp=100*(clean-scores["macro_f1"]),
                         subject_accuracy=float(np.mean([(pred[s]==y[s]).mean() for s in subjects])),
                         **{c+"_f1":scores["per_class"][c]["f1"] for c in classes},
                         w_joint=w[0], w_skeleton=w[1], w_box=w[2],
                         confusion=scores["confusion_matrix"]))
    print(json.dumps(dict(rows=rows, inputs=digest.hexdigest(),
                          outage_macro_f1=float(np.mean([r["macro_f1"] for r in rows[1:]]))),
                     allow_nan=False))


if __name__ == "__main__":
    main()
