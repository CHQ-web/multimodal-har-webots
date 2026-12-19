"""Plot all paired outage scores and a cross-dataset overview from verified files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from real_data import checksum, table
from safer_quality import read, require

LABELS = {"pose":"All joints", "upper":"Upper body", "lower":"Lower body",
          "box":"Box features", "both":"Both streams"}
PALETTE = LinearSegmentedColormap.from_list("scores",["#fcddc7","#faf3e6","#c0e4df","#399b98","#084961"])


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def heatmap(ax, matrix, labels, title):
    values = np.asarray(matrix)*100
    ax.imshow(values, cmap=PALETTE, vmin=0, vmax=100, aspect="auto")
    ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=13, color="#193348")
    ax.set_xticks(range(4), list("ABCD"), weight="bold")
    ax.set_yticks(range(len(labels)), labels, fontsize=10)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=7)
    ax.spines[:].set_visible(False)
    for i, row in enumerate(values):
        for j, score in enumerate(row):
            ax.text(j,i,f"{score:.1f}", ha="center", va="center",
                    weight="bold" if score==max(row) else "normal",
                    color="white" if score>72 else "#142e42", fontsize=10)


def export(root):
    proof = read(root/"verification.json")
    require(proof["status"]=="PASS" and proof["verified_claims"]==4 and not proof["test_used"],
            "Expected verified run")
    for name,digest in proof["files"].items():
        require(checksum(root/name)==digest, "Changed file " + name)
    data = read_rows(root/"conditions.csv")
    scores = {(r["domain"],r["source"],r["position"],int(r["frames"]),r["model"]):
                 float(r["macro_f1"]) for r in data}
    require(len(data)==len(scores)==372, "Conditions incomplete")
    summary = read_rows(root/"summary.csv")
    by_group = {(r["domain"],r["source"],r["model"]):float(r["macro_f1"]) for r in summary}
    overview = []
    for domain in ("Combined","SAFER","UP-Fall"):
        for a in "ABCD":
            rows = [r for r in data if r["domain"]==domain and r["model"]==a and int(r["frames"])]
            clean = scores[domain,"clean","none",0,a]
            overall = by_group[domain,"all",a]
            require(np.isclose(np.mean([float(r["macro_f1"]) for r in rows]),overall),"Bad mean")
            row = dict(domain=domain,model=a,clean=clean,outages=overall,drop_pp=100*(clean-overall))
            row.update({k:by_group[domain,k,a] for k in LABELS})
            for pos in ("middle","tail"):
                for n in (4,8,16):
                    row[f"{pos}_{n}"] = np.mean([scores[domain,k,pos,n,a] for k in LABELS])
            overview.append(row)
    table(root/"overview.csv",overview,list(overview[0]))
    with plt.rc_context({"font.family":"DejaVu Sans","text.color":"#193348",
                         "xtick.color":"#193348","ytick.color":"#193348"}):
        for domain, suffix in (("Combined","combined"),("SAFER","safer"),("UP-Fall","upfall")):
            fig, axes = plt.subplots(1,2,figsize=(11.6,8.4))
            for ax,pos,title in zip(axes,("middle","tail"),("Middle of window","End of window")):
                matrix,labels=[],[]
                for src,label in LABELS.items():
                    for n in (4,8,16):
                        matrix.append([scores[domain,src,pos,n,a] for a in "ABCD"])
                        labels.append(f"{label}    {n:2d} f")
                heatmap(ax,matrix,labels,title)
                for i in (2.5,5.5,8.5,11.5):
                    ax.axhline(i,color="white",linewidth=3)
            fig.text(.045,.946,f"{domain} validation    /    Contiguous feature loss",fontsize=18,weight="bold")
            fig.text(.045,.904,"Macro-F1 (%)    •    A   GCN-TCN      B   Masked GCN-TCN      "
                     "C   A + joint dropout      D   B + joint dropout",fontsize=11)
            fig.text(.045,.054,"4, 8 and 16 frames correspond to 160, 320 and 640 ms on the 25 Hz grid.  "
                     "Bold marks the highest score per row.",fontsize=10)
            fig.text(.045,.026,"Missing features are set to zero. Box features include displacement, "
                     "size and the observation flag. Validation only.",fontsize=10)
            fig.subplots_adjust(left=.18,right=.975,bottom=.095,top=.79,wspace=.61)
            for fmt in ("png","pdf"):
                fig.savefig(root/f"occlusion_{suffix}.{fmt}",dpi=155)
            plt.close(fig)
    print("Exported three PNG/PDF pairs and overview.csv",root)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    export(parser.parse_args().run)
