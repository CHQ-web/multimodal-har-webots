"""Summarize a verified run and check the previous SAFER validation subset."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from real_data import BASE, checksum, table
from safer_quality import read, require

PREVIOUS = BASE / "results/safer_training_v1/development_20261216_053246_106311"
MODELS = {"reference": ("GCN-TCN", "#145880"), "masked": ("Masked GCN-TCN", "#bd521c")}


def report(out):
    receipt = read(out / "verification.json")
    require(receipt["status"] == "PASS" and receipt["verified_claims"] == 2
            and receipt["receipt"] == checksum(out / "receipt.json"), "Unverified run")
    for root in (out, PREVIOUS):
        for name, sha in read(root / "receipt.json").items():
            require(checksum(root / name) == sha, "Changed artifact " + name)
    cfg = read(out / "config.json")
    data = Path(cfg["data"])
    old = Path(read(data / "sources.json")["safer_root"])
    old_manifest = read(PREVIOUS / "config.json")["windows_sha256"]
    require(checksum(old / "windows.json") == old_manifest
            and checksum(data / "windows.json") == cfg["windows_sha256"], "Different manifest")
    for root in (old, data):
        require(checksum(root / "validation.npz") == read(root / "windows.json")["splits"]["validation"]["sha256"],
                "Unexpected validation windows")
    with np.load(old / "validation.npz") as a, np.load(data / "validation.npz") as b:
        mask = b["domain"] == "SAFER"
        for k in ("scene", "end", "track", "y", "X", "motion"):
            require(np.array_equal(a[k], b[k][mask]), "Changed SAFER " + k)
        require(np.array_equal(np.char.add("SAFER/", a["subject"]), b["subject"][mask]),
                "Changed subjects")
    rows = []
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1.65, 1]})
    for i, (key, (name, color)) in enumerate(MODELS.items()):
        v = receipt["scores"][key]
        first = read(PREVIOUS / key / "metrics.json")["validation"]
        stats = read(out / key / "metrics.json")
        with (out / key / "history.csv").open(encoding="utf-8-sig") as f:
            history = list(csv.DictReader(f))
        left.plot([int(h["epoch"]) for h in history], [float(h["validation_macro_f1"]) for h in history],
                  lw=1.7, label=name, color=color)
        left.scatter(stats["best_epoch"], v["macro_f1"], s=80, c=color,
                     edgecolor="white", zorder=5)
        values = [v["by_domain"][d]["macro_f1"] for d in ("SAFER", "UP-Fall")] + [v["macro_f1"]]
        y = np.arange(3) + (i-.5)*.31
        right.scatter(values, y, s=60, c=color)
        for score, pos in zip(values, y):
            right.annotate(f"{score:.2%}", (score, pos), xytext=(8, -4),
                           textcoords="offset points", color=color, weight="bold")
        for source, scores in [("SAFER", v["by_domain"]["SAFER"]), ("UP-Fall", v["by_domain"]["UP-Fall"]),
                               ("Combined", v)]:
            rows.append(dict(model=name, source=source, windows=sum(map(sum, scores["confusion_matrix"])),
                        accuracy=scores["accuracy"], macro_f1=scores["macro_f1"],
                        first_round_macro_f1=first["macro_f1"] if source=="SAFER" else "",
                        change_pp=100*(scores["macro_f1"]-first["macro_f1"]) if source=="SAFER" else "",
                        **{k+"_f1":s["f1"] for k,s in scores["per_class"].items()}))
    table(out / "validation_by_source.csv", rows, list(rows[0]))
    left.set(title="Combined validation Macro-F1 by epoch", xlabel="Epoch", ylim=(None, 1.015))
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.grid(axis="y", alpha=.22)
    left.legend(frameon=False, loc="lower right")
    right.set(title="Selected checkpoints by source", yticks=range(3),
              yticklabels=["SAFER", "UP-Fall", "Combined"], ylim=(2.5, -.5))
    right.set_xlim(min(.9, min(r["macro_f1"] for r in rows)-.015), 1.04)
    right.set_xticks([.85,.90,.95,1.])
    right.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.grid(axis="x", alpha=.22)
    for ax in (left, right):
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
    fig.suptitle("SAFER + UP-Fall    /    Round 2 validation", fontsize=16, weight="bold")
    fig.text(.05,.025,"Dots on curves mark selected epochs.   1,070 SAFER + 4,087 UP-Fall windows.   "
                       "One seed per model.   No test data.", color="#475569")
    fig.tight_layout(rect=(0,.065,1,.98))
    fig.savefig(out / "validation_comparison.png", dpi=175)
    plt.close(fig)
    print("Verified identical SAFER validation windows", int(mask.sum()))
    print((out / "validation_by_source.csv").read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    report(parser.parse_args().run)
