"""Paired random joint dropout on SAFER validation windows only."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from real_data import BASE, checksum, write_json
from safer_quality import audit, read, require
from train_safer_gcn_tcn import MODELS, score_saved, verify_run, write_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--augmented", type=Path, help="Second pair trained with joint dropout")
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    require(a.repeats >= 2 and a.seed >= 0, "Need >=2 repeats and nonnegative seed")
    cfg = read(a.run/"config.json")
    require(cfg["mode"] == "development" and set(cfg["models"]) == set(MODELS), "Need both formal models")
    quality, arrays, _, _ = audit(a.root)
    device = torch.device(a.device)
    verify_run(a.run, arrays, quality, device)
    groups = {k: (a.run, k, cfg) for k in MODELS}
    labels = {"reference": "GCN-TCN", "masked": "Masked GCN-TCN"}
    if a.augmented:
        other = read(a.augmented/"config.json")
        require(other["mode"] == "development" and set(other["models"]) == set(MODELS)
                and not cfg.get("joint_dropout") and other.get("joint_dropout", 0) > 0,
                "Expected original and augmented pairs")
        for field in ("seed","lr","weight_decay","batch_size","epochs","patience","selection","optimizer"):
            require(cfg[field] == other[field], "Different " + field)
        verify_run(a.augmented, arrays, quality, device)
        groups = dict(A=(a.run,"reference",cfg), B=(a.run,"masked",cfg),
                      C=(a.augmented,"reference",other), D=(a.augmented,"masked",other))
        labels = dict(A="A  GCN-TCN", B="B  Masked", C="C  GCN-TCN + dropout", D="D  Masked + dropout")
    out = (a.output or a.root/"results"/"safer_missing_v1") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    d = arrays["validation"]
    x = d["X"]
    visible = x[..., 3] > .5
    ids = np.flatnonzero(visible)
    write_json(out/"config.json", dict(run=str(a.run.resolve()), windows=cfg["windows_sha256"],
               augmented=str(a.augmented.resolve()) if a.augmented else None, labels=labels,
               weights={k: checksum(path/model/"best.pth") for k,(path,model,_) in groups.items()},
               seed=a.seed, repeats=a.repeats, split="validation", windows_count=len(x),
               protocol="Nested random permutation of visible window-frame-joints, zero all four channels, preserve motion",
               numpy=np.__version__, device=str(device), script=checksum(Path(__file__))))
    rows, summary, base = [], [], {}
    for pct in range(0, 51, 10):
        count = round(len(ids)*pct/100)
        for seed in range(a.seed, a.seed+(a.repeats if pct else 1)):
            drop = np.random.default_rng(seed).permutation(ids)[:count]
            z = x.copy(order="C")
            z.reshape(-1, 4)[drop] = 0
            require(np.count_nonzero(z[..., 3] > .5) == len(ids)-count, "Mask mismatch")
            batch = dict(arrays, validation=dict(d, X=z))
            for name, (path,model,config) in groups.items():
                folder = path/model
                _, m, _, _, _ = score_saved(folder, model, batch, config, device)
                if not pct:
                    require(m["confusion_matrix"] == read(folder/"metrics.json")["validation"]["confusion_matrix"], "Baseline changed")
                    base[name] = m["macro_f1"]
                rows.append(dict(extra_pct=pct, seed=seed, model=name,
                    total_missing_pct=100*(1-(len(ids)-count)/visible.size),
                    accuracy=m["accuracy"], macro_f1=m["macro_f1"],
                    f1_drop_pp=100*(base[name]-m["macro_f1"]), subject_acc=m["mean_subject_accuracy"],
                    **{k+"_f1": v["f1"] for k,v in m["per_class"].items()}))
        for name in groups:
            group = [r for r in rows if r["model"] == name and r["extra_pct"] == pct]
            row = dict(extra_pct=pct, model=name, n=len(group))
            for k in list(group[0])[3:]:
                vals = [r[k] for r in group]
                row[k] = float(np.mean(vals))
                row[k+"_sd"] = float(np.std(vals, ddof=1)) if pct else 0.
            summary.append(row)
            print(f"{pct:2}% {name:10} accuracy={row['accuracy']:.4f} Macro-F1={row['macro_f1']:.4f} +/- {row['macro_f1_sd']:.4f}")
        write_rows(out/"runs.csv", rows)
        write_rows(out/"summary.csv", summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, key, title in zip(axes, ["macro_f1", "f1_drop_pp"], ["Validation Macro-F1", "Macro-F1 drop (percentage points)"]):
        for name, label in labels.items():
            g = [r for r in summary if r["model"] == name]
            ax.errorbar([r["extra_pct"] for r in g], [r[key] for r in g],
                        yerr=[r[key+"_sd"] for r in g], marker="o", capsize=3, label=label)
        ax.set(xlabel="Visible joints removed (%)", title=title)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(out/"robustness.png", dpi=180)
    print("Completed", out)


if __name__ == "__main__":
    main()
