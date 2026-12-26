"""Plot paired development averages from the M11-M14 audit."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from semantic_walk import ARMS


def plot(root):
    with (root / "summary.csv").open(encoding="utf-8-sig") as f:
        rows = {(r["subset"], r["arm"]): r for r in csv.DictReader(f)}
    fig, axes = plt.subplots(2, 4, figsize=(13, 8))
    fig.subplots_adjust(left=.074, right=.975, top=.77, bottom=.145, hspace=.67, wspace=.29)
    ink, grey = "#122e45", "#52687c"
    colors = ["#7991a6", "#144d70", "#798c96", "#ba5513", "#217972", "#7875a3"]
    fig.text(.04, .92, "Walking protection and its cost in standing errors", weight="bold", fontsize=21, color=ink)
    fig.text(.04, .872, "Semantic2D development windows    /    Five frozen visual seeds    /    All values in percent", fontsize=11, color=grey)
    metrics = [("walk_stand", "Walk → Stand", 52), ("stand_walk", "Stand → Walk", 21),
               ("sit_recall", "Sitting recall", 103), ("macro_f1", "Macro-F1", 103)]
    for i, subset in enumerate(("Lobby", "Floors")):
        first = rows[subset, "M10"]
        label = ["LOBBY", "FLOORS 4 + 8"][i]
        for field in ("walk", "stand", "sit"):
            label += "     /     " + str(int(float(first[field]))) + " " + field
        fig.text(.04, [.814, .418][i], label, color=grey, weight="bold", fontsize=10)
        for j, (key, title, cap) in enumerate(metrics):
            ax = axes[i, j]
            values = [100 * float(rows[subset, a][key]) for a in ARMS]
            ax.barh(ARMS, values, height=.62, color=colors)
            ax.set(xlim=(0, cap), ylim=(5.6, -.6), xticks=[])
            ax.set_title(title + ("  ↓" if j < 2 else "  ↑"), loc="left", color=ink,
                         fontsize=11, weight="bold", pad=8)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9, labelcolor=ink)
            for k,v in enumerate(values):
                ax.text(v+.018*cap, k, f"{v:.1f}", va="center", fontsize=9, color=ink)
    fig.text(.04, .077, "M9  gated fusion     ·     M10  joint baseline     ·     M11  visual protection     ·     M12  sustained motion     ·     M13  conflict gate     ·     M14  adaptive boundary", fontsize=9.5, color=ink)
    fig.text(.04, .036, "M11–M14 preserve all M10 Sitting decisions and abstentions by design. Error rates use all windows of the true class.", fontsize=9.5, color=grey)
    for ext in ("png", "pdf"):
        fig.savefig(root / ("walking." + ext), dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
