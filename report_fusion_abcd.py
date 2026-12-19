"""Plot a verified Open-ScientistTwo A/B/C/D experiment and export the level averages."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np

from real_data import checksum, table
from safer_quality import read, require
from evaluate_fusion_abcd import DOMAINS, LEVELS

NAMES = {"A":"GCN-TCN", "B":"Masked GCN-TCN",
         "C":"GCN-TCN + dropout", "D":"Masked GCN-TCN + dropout"}
COLORS = {"A":"#296397", "B":"#c06c24", "C":"#00806e", "D":"#853f87"}


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def report(out):
    receipt = read(out / "verification.json")
    require(receipt["status"] == "PASS" and receipt["verified_claims"] == 4
            and receipt["conditions"] == 104 and receipt["test_used"] is False, "Verify first")
    for filename, expected in receipt["files"].items():
        require(checksum(out / filename) == expected, "Changed result " + filename)
    data = rows(out / "summary.csv")
    effects = rows(out / "paired_effects.csv")
    claims = {r["label"]:r["value"] for r in read(out / "claims.json")}
    cfg = read(out / "config.json")
    models = {}
    for arm in NAMES:
        src = Path(cfg["ab" if arm in "AB" else "cd"])
        folder = "reference" if arm in "AC" else "masked"
        train = read(src / folder / "metrics.json")
        require(train["checkpoint_sha256"] == read(out / "snapshots" / arm / "config.json")["weight_sha"],
                "Unexpected training run")
        models[arm] = train
    fig, axes = plt.subplots(2, 2, figsize=(12,8.6))
    summaries = []
    for source, ax, title in zip(DOMAINS, axes.flat,
            ("Combined   /   5,157 windows", "SAFER   /   1,070 windows", "UP-Fall   /   4,087 windows")):
        for arm in NAMES:
            values = [r for r in data if r["domain"] == source and r["model"] == arm]
            require([int(v["extra_pct"]) for v in values] == list(LEVELS), "Incomplete curve")
            y = np.array([float(v["macro_f1"]) for v in values])
            sd = np.array([float(v["macro_f1_sd"]) for v in values])
            ax.plot(list(LEVELS), y, color=COLORS[arm], marker="os^D"["ABCD".index(arm)],
                    linewidth=2, markersize=5, linestyle="--" if arm in "AB" else "-",
                    label=f"{arm}   {NAMES[arm]}")
            ax.fill_between(list(LEVELS), y-sd, y+sd, color=COLORS[arm], alpha=.11)
            if source == "Combined":
                require(abs(float(y.mean())-claims[arm]) < 1e-12, "Wrong mean")
            summaries.append(dict(domain=source, model=arm, best_epoch=models[arm]["best_epoch"],
                     epochs_run=models[arm]["epochs_run"], accuracy_0=values[0]["accuracy"],
                     accuracy_50=values[-1]["accuracy"], macro_f1_0=y[0], macro_f1_50=y[-1],
                     macro_f1_50_sd=sd[-1], mean_six=float(y.mean()),
                     mean_corrupted=float(y[1:].mean()), drop_pp=100*(y[0]-y[-1])))
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=9)
        ax.set_ylabel("Macro-F1")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(top=1.015)
    ax = axes[1,1]
    ax.set_title("Change with augmentation   /   Combined", loc="left", fontsize=12, weight="bold", pad=9)
    subset = [r for r in effects if r["domain"] == "Combined"]
    for key, arm, label in (("C_minus_A","C","C minus A"), ("D_minus_B","D","D minus B")):
        values = [float(v[key+"_pp"]) for v in subset]
        ax.plot(list(LEVELS), values, color=COLORS[arm], linewidth=2, marker="^" if arm=="C" else "D",
                label=label)
    ax.axhline(0, color="#6c7a8a", linewidth=.9)
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.set_ylabel("Macro-F1 change (percentage points)")
    for ax in axes.flat:
        ax.set_xticks(list(LEVELS))
        ax.set_xlabel("Additional removal of visible joints (%)")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.grid(axis="y", color="#dfe6ed", linewidth=.8)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
    fig.suptitle("SAFER + UP-Fall    /    Round 2 joint dropout ablation", fontsize=16, weight="bold", y=.979)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(.5,.945), fontsize=10)
    fig.text(.065,.022,"Bands show ±1 sample SD across five paired masks per nonzero level.   "
                       "One training seed per model.   Validation only.", color="#40546a", fontsize=10)
    fig.tight_layout(rect=(.01,.05,.99,.9), w_pad=2.8, h_pad=2.0)
    fig.savefig(out / "ablation.png", dpi=160)
    plt.close(fig)
    table(out / "overview.csv", summaries, list(summaries[0]))
    print((out / "overview.csv").read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    report(parser.parse_args().out.resolve())
