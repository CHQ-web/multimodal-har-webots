"""Local aggregate comparison figure, no frame or participant data."""
import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    with (root/"summary.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    fig,axs=plt.subplots(2,3,figsize=(12,6.9))
    fig.subplots_adjust(left=.075,right=.98,top=.79,bottom=.16,wspace=.19,hspace=.56)
    dark="#183048"
    fig.text(.042,.928,"Standing recall and walking errors",fontsize=20,weight="bold",color=dark)
    fig.text(.042,.878,"Semantic2D   /   P4 visual baseline   /   Development windows   /   Mean across five frozen seeds",
             color="#45596c",fontsize=11)
    for i,grp in enumerate(("Lobby","Floors")):
        rr=[r for r in rows if r["subset"]==grp]
        for j,(col,name) in enumerate([("stand_recall","Standing recall"),("stand_walk","Standing → Walking"),
                                       ("walk_stand","Walking → Standing")]):
            ax=axs[i,j]
            v=np.array([float(r[col])*100 for r in rr])
            cap=[78,47,32][j]
            color=["#596f82","#a3b2c1","#007c78","#355db7","#a3b2c1","#a3b2c1"]
            ax.barh(range(6),v,color=color,height=.67)
            ax.set_yticks(range(6),[r["arm"] for r in rr])
            ax.set_xlim(0,cap)
            ax.set_ylim(5.6,-.6)
            ax.set_xticks([])
            ax.tick_params(length=0,labelcolor=dark,labelsize=9)
            ax.spines[:].set_visible(False)
            ax.set_title(name,loc="left",color=dark,fontsize=11,fontweight="bold",pad=7)
            for y,value in enumerate(v):
                ax.text(value+cap*.015,y,f"{value:.1f}%",va="center",fontsize=9,color=dark)
    fig.text(.043,.825,"LOBBY     13 Standing  /  13 Walking",fontsize=9,color="#375577",weight="bold")
    fig.text(.043,.44,"FLOORS 4 + 8     77 Standing  /  19 Walking",fontsize=9,color="#375577",weight="bold")
    fig.text(.043,.082,"M1  P4     ·     M2  P4 + visual motion     ·     M3  L8     ·     M4  weighted L8     ·     M5  weighted L11-D     ·     M6  M2 + weighted L11-D",fontsize=9,color=dark)
    fig.text(.043,.044,"Rates use all windows of the true class. Abstentions count as missed detections. Scales differ by column.",fontsize=9,color="#45596c")
    for ext in ("png","pdf"):
        fig.savefig(root/("standing_comparison."+ext),dpi=140)
    plt.close(fig)


if __name__=="__main__":
    plot(Path(sys.argv[1]))
