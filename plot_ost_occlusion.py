"""Render a verified SAFER outage comparison without re-running the models."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from evaluate_ost_occlusion import POLICIES, SOURCES
from real_data import checksum
from safer_quality import read, require


def render(folder):
    receipt = read(folder/"verification.json")
    require(receipt["status"]=="PASS" and receipt["verified_claims"]==4,"Unverified run")
    for file, digest in receipt["files"].items():
        require(checksum(folder/file)==digest, "Changed artifact: "+file)
    with (folder/"conditions.csv").open(encoding="utf-8-sig",newline="") as stream:
        scores = {(r["policy"],r["source"],r["position"],int(r["frames"])):100*float(r["macro_f1"])
                  for r in csv.DictReader(stream)}
    require(len(scores)==124, "Incomplete grid")
    cmap = LinearSegmentedColormap.from_list("outage",["#932f45","#e99861","#fff2d4","#95cfc1","#106963"])
    fig, axes = plt.subplots(2,2,figsize=(12.6,8.6))
    fig.subplots_adjust(left=.11,right=.97,top=.80,bottom=.17,wspace=.35,hspace=.48)
    fig.text(.028,.935,"Continuous feature loss on SAFER",fontsize=21,weight="bold",color="#163149")
    fig.text(.028,.89,"Validation Macro-F1 (%)    /    1,070 windows    /    6 subjects    /    25 Hz",
             fontsize=11,color="#475f70")
    names = ("Zero fill","Causal hold","Equal fusion","Visibility-weighted fusion")
    for ax,policy,title in zip(axes.flat,POLICIES,names):
        z = np.array([[scores[policy,src,pos,n] for pos in ("middle","tail") for n in (4,8,16)]
                      for src in SOURCES])
        im = ax.imshow(z,cmap=cmap,vmin=15,vmax=96,aspect="auto")
        ax.set_title(title,loc="left",weight="bold",fontsize=12,pad=10)
        ax.set_title(f"Mean  {z.mean():.2f}%",loc="right",fontsize=11,pad=10,color="#385669")
        ax.set(yticks=range(5),yticklabels=["Full pose","Upper body","Lower body","Box","Both"],
               xticks=range(6),xticklabels=["Mid 4","Mid 8","Mid 16","End 4","End 8","End 16"])
        ax.tick_params(length=0,pad=6)
        ax.axvline(2.5,color="white",lw=2.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (i,j),value in np.ndenumerate(z):
            ax.text(j,i,f"{value:.2f}",ha="center",va="center",fontsize=10,
                    color="white" if value>84 or value<30 else "#10283b")
    fig.colorbar(im,cax=fig.add_axes([.11,.088,.86,.018]),orientation="horizontal",ticks=[15,30,45,60,75,90,96])
    fig.text(.11,.018,"Mid / End = location of the 4-, 8- or 16-frame gap. Means exclude the unmodified control.",
             color="#385669",fontsize=10)
    for ext in ("pdf","png"):
        fig.savefig(folder/("occlusion."+ext),dpi=160)
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    render(p.parse_args().folder)
