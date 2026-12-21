"""Draw the primary matched comparison only from verified local result tables."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from report_xrf_sitting import A, J, checked, read, require


def plot(out):
    proof = read(out/"report_receipt.json")
    require(proof["status"]=="PASS","No audited report")
    for name,sha in proof["sha"].items():
        checked(out/name,sha)
    with (out/"per_subject.csv").open(encoding="utf-8-sig") as f:
        people = list(csv.DictReader(f))
    stats = read(out/"paired.json")
    scores = {r["model"]:r for r in stats["scores"]}
    a,j = scores[A],scores[J]
    require(a["walking"]==j["walking"]==0 and a["n"]==j["n"]==112 and len(people)==18,"Unexpected cohort")
    ink,muted,teal,orange = "#132d3a","#466273","#006e76","#c34a1e"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.labelcolor":ink,
                         "xtick.color":muted,"ytick.color":ink,"pdf.fonttype":42})
    fig=plt.figure(figsize=(12,6.8),facecolor="white")
    fig.text(.045,.93,"Sitting recognition on XRF55",size=20,weight="bold")
    fig.text(.045,.881,"112 non-overlapping windows from 18 participants  /  Frozen models  /  Training seed 2026",
             size=11,color=muted)
    handles=[Line2D([],[],marker=mark,lw=0,color=c,markersize=8,label=name)
             for name,c,mark in [("GCN-TCN",teal,"o"),("J3",orange,"D")]]
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.975,.97),frameon=False,ncol=2,
               handletextpad=.2,columnspacing=1,fontsize=11)
    left=fig.add_axes([.048,.32,.397,.42])
    right=fig.add_axes([.608,.18,.35,.55])
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
        ax.set_xticks([0,25,50,75,100])
        ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    fig.text(.045,.797,"A    Predictions across all windows",size=13,weight="bold")
    fig.text(.525,.797,"B    Sitting recall by participant",size=13,weight="bold")
    left.set(ylim=(0,4.7),xlim=(0,100),yticks=[])
    for label,k,y in [("Correctly predicted Sitting","sitting",3.48),
                      ("Misclassified as Standing","standing",1.1)]:
        left.text(0,y+.6,label,fontsize=11,weight="bold")
        for r,color,offset in [(a,teal,0),(j,orange,-.58)]:
            v=r[k+"_pct"]
            left.barh(y+offset,100,height=.46,color="#edf2f5")
            left.barh(y+offset,v,height=.46,color=color)
            left.text(v-1.5 if v>70 else v+1.5,y+offset,f"{v:.2f}%  ({r[k]})",
                      color="white" if v>70 else ink,ha="right" if v>70 else "left",
                      va="center",weight="bold",size=10)
    delta=stats["sitting"]["j3_minus_gcn_pp"]
    lo,hi=stats["sitting"]["paired_subject_bootstrap95_pp"]
    fig.text(.045,.208,f"Sitting recall difference (J3 − GCN-TCN)   {delta:+.2f} pp",size=11,weight="bold")
    fig.text(.045,.164,f"95% paired participant bootstrap interval   [{lo:+.2f}, {hi:+.2f}] pp",size=10,color=muted)
    right.set(xlim=(-3,103),ylim=(len(people)-.4,-.6))
    right.grid(axis="x",color="#d6e1e6",lw=.7)
    right.set_yticks(range(len(people)),[f"{r['subject'][-3:]}    (n={r['n']})" for r in people],fontsize=9)
    for y,r in enumerate(people):
        g,b=float(r["GCN_sitting_pct"]),float(r["J3_sitting_pct"])
        right.plot([g,b],[y,y],color="#aabbc6",lw=1.7)
        right.plot(g,y,"o",color=teal,ms=8)
        right.plot(b,y,"D",color=orange,ms=4.6,mec="white",mew=.6)
    fig.text(.045,.054,"Each window has a Sitting label. Neither model predicted Walking. Overlapping symbols indicate ties.  pp = percentage points.",
             fontsize=9.6,color=muted)
    for ext in ("png","pdf"):
        fig.savefig(out/("sitting_comparison."+ext),dpi=180)
    plt.close(fig)


if __name__=="__main__":
    plot(Path(sys.argv[1]))
