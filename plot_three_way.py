"""Aggregate development plots for the report."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    with (root/"summary.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(2,3,figsize=(12.2,8.2))
    fig.subplots_adjust(left=.075,right=.98,top=.775,bottom=.14,hspace=.62,wspace=.2)
    ink="#162e41"
    fig.text(.045,.922,"Standing, sitting and walking across seven configurations",fontsize=19,weight="bold",color=ink)
    fig.text(.045,.877,"Semantic2D   /   Paired development windows   /   Five frozen visual seeds   /   Lower is better for the first two columns",fontsize=10,color="#486174")
    for i,sub in enumerate(("Lobby","Floors")):
        rr=[r for r in rows if r["subset"]==sub and r["arm"]!="M10_no_L8"]
        text=["LOBBY     13 walking   ·   13 standing   ·   4 sitting","FLOORS 4 + 8     19 walking   ·   77 standing   ·   25 sitting"][i]
        fig.text(.045,[.817,.425][i],text,fontsize=10,weight="bold",color="#40607b")
        for j,(key,title) in enumerate([("stand_sit","Standing → Sitting (%)"),("swaps","Walking ↔ Standing errors (count)"),("macro_f1","Three-class Macro-F1 (%)")]):
            ax=axes[i,j]
            values=[float(r[key])*(1 if j==1 else 100) for r in rr]
            cap=[52,32,100][j]
            ax.set_title(title,loc="left",fontsize=11,color=ink,fontweight="bold",pad=9)
            ax.barh(range(7),values,height=.62,color=["#6a8095","#457497","#6a8095","#c77a26","#799aab","#247a80","#05504e"])
            ax.set(ylim=(6.65,-.65),xlim=(0,cap),xticks=[])
            ax.set_yticks(np.arange(7),[r["arm"] for r in rr])
            ax.tick_params(length=0,labelsize=9,labelcolor=ink)
            ax.spines[:].set_visible(False)
            for k,v in enumerate(values):
                ax.text(v+.015*cap,k,f"{v:.1f}",color=ink,fontsize=9,va="center")
    fig.text(.045,.079,"M1  P4    ·    M3  L8    ·    M4  weighted L8    ·    M7  geometry    ·    M8  geometry + L8    ·    M9  learned gate    ·    M10  joint three-class scoring",fontsize=9,color=ink)
    fig.text(.045,.043,"Error counts are averaged over seeds. Recall includes abstentions as misses. The two evaluation cohorts differ in size.",fontsize=9,color="#486174")
    for ext in ("png","pdf"):
        fig.savefig(root/("three_way."+ext),dpi=135)
    plt.close(fig)


if __name__=="__main__":
    plot(Path(sys.argv[1]))
