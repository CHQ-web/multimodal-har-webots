"""Plot detector trade-offs using verified Open-ScientistTwo tables only."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from real_data import checksum
from safer_quality import read, require


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    out = p.parse_args().run
    receipt=read(out/"verification.json")
    require(receipt["status"]=="PASS" and receipt["verified_claims"]==5,"Incomplete validation")
    def rows(f):
        require(checksum(out/f)==receipt["files"][f],"Changed scores")
        with (out/f).open(encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))
    scores, sweep = rows("scores.csv"), rows("thresholds.csv")
    arms = [("rf_nano","384","RF-DETR Nano","#006e68"),("yolo11n","640","YOLO11n","#365995"),
            ("yolo26n","640","YOLO26n","#ae4c25"),("yolo11n","384","YOLO11n","#365995"),
            ("yolo26n","384","YOLO26n","#ae4c25")]
    fig,(left,right)=plt.subplots(1,2,figsize=(13,5.8),gridspec_kw={"width_ratios":[1.12,1]})
    fig.subplots_adjust(left=.075,right=.95,bottom=.245,top=.72,wspace=.43)
    fig.text(.046,.911,"Pedestrian detection on the MOT development subset",weight="bold",fontsize=19,color="#183646")
    fig.text(.046,.845,"MOT17-02, MOT17-11 and MOT20-01     /     1,929 frames     /     47,887 positive boxes     /     IoU ≥ 0.50",
             fontsize=11,color="#436172")
    for i,(name,size,label,color) in enumerate(arms):
        group=[r for r in sweep if (r["detector"],r["size"])==(name,size)]
        vals=[float(r["f1"])*100 for r in group]
        left.plot([float(r["conf"]) for r in group],vals,label=f"{label} {size}",
                  color=color,linestyle="--" if i>=3 else "-",lw=2.2)
        entry=next(r for r in scores if r["sequence"]=="ALL" and r["stage"]=="tracked" and
                   (r["detector"],r["size"])==(name,size))
        for k,key in enumerate(("precision","recall")):
            val=100*float(entry[key])
            bars=right.barh(i+(k-.5)*.35,val,height=.32,color=("#355f88","#119488")[k],
                            label=("Precision","Recall")[k] if i==0 else None)
            right.bar_label(bars,fmt="%.1f",padding=4,fontsize=9)
    left.set(xlabel="Confidence threshold",ylabel="Person F1 (%)",xlim=(.1,.95),ylim=(0,80))
    left.legend(fontsize=9,ncol=2,loc="upper right",frameon=False)
    right.set(yticks=np.arange(5),yticklabels=[f"{a[2]} {a[1]}" for a in arms],xlim=(0,111),
              xlabel="Matched active track boxes (%)")
    right.invert_yaxis()
    right.legend(loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2,frameon=False)
    for ax,title in zip((left,right),("Detector threshold sweep","Fixed ByteTrack settings")):
        ax.set_axisbelow(True)
        ax.grid(alpha=.18)
        ax.spines[["right","top"]].set_visible(False)
        ax.set_title(title,loc="left",weight="bold",pad=12)
    fig.text(.046,.032,"Frame-level matching only. Track boxes have a nonnegative ID. The plots do not measure identity continuity or action recognition.",
             color="#436172",fontsize=9.5)
    for ext in ("png","pdf"):
        fig.savefig(out/("detectors."+ext),dpi=155)
    plt.close(fig)


if __name__=="__main__":
    main()
