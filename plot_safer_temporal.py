"""Compare clean and stressed Macro-F1 with independently measured inference times."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_ost_temporal import NAMES
from real_data import checksum
from safer_quality import read, require


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    root = p.parse_args().run
    receipt = read(root/"verification.json")
    require(receipt["status"]=="PASS" and not receipt["test_used"],"Unverified run")
    for f,h in receipt["files"].items():
        require(checksum(root/f)==h,"Changed scores")
    timing = [read(f) for f in sorted(root.glob("timing_*/latency.json"))]
    require(len(timing)>0,"Run benchmark_safer_temporal.py first")
    fig,(ax,bx) = plt.subplots(1,2,figsize=(12,5.6),gridspec_kw={"width_ratios":[1.75,1]})
    fig.subplots_adjust(left=.175,right=.956,top=.73,bottom=.22,wspace=.48)
    fig.text(.045,.90,"Temporal backbones on SAFER",weight="bold",fontsize=20,color="#172e45")
    fig.text(.045,.834,"1,070 validation windows   /   6 subjects   /   32 frames   /   RTX 4050 Laptop",
             fontsize=11,color="#445c71")
    for i,(name,label,color) in enumerate(zip(NAMES,["GCN-TCN","GCN-LSTM"],["#116e72","#ae522d"])):
        rows = read(root/(name+".json"))["rows"]
        def mean(cond,src=None):
            return 100*np.mean([r["macro_f1"] for r in rows if r["condition"]==cond
                                and (src is None or r["source"]==src)])
        scores = [mean("clean"),mean("random"),mean("zero"),mean("hold"),mean("zero","box")]
        times = [[s["median_ms"] for run in timing for s in run["results"]
                  if s["model"]==name and s["batch"]==b] for b in (1,32)]
        for a,v in ((ax,scores),(bx,[np.median(t) for t in times])):
            bars = a.barh(np.arange(len(v))+(i-.5)*.35,v,height=.31,color=color,label=label)
            a.bar_label(bars,fmt="%.2f",padding=4,fontsize=9)
    for a,title,names,limit in (
        (ax,"Macro-F1 (%)",["Original","Random joint loss","Outages / zero fill","Outages / hold","Box loss / zero fill"],110),
        (bx,"Classifier latency (ms)",["Batch 1","Batch 32"],max(4.8,max(b.get_width() for b in bx.patches)*1.25))):
        a.set_title(title,loc="left",fontsize=12,pad=12,weight="bold")
        a.set(xlim=(0,limit),yticks=range(len(names)),yticklabels=names)
        a.invert_yaxis()
        a.set_axisbelow(True)
        a.grid(axis="x",alpha=.18)
        a.spines[["left","right","top"]].set_visible(False)
        a.tick_params(length=0,pad=6)
    fig.legend(*ax.get_legend_handles_labels(),loc="lower left",bbox_to_anchor=(.035,.065),ncol=2,frameon=False)
    fig.text(.045,.034,f"Outages average 30 conditions. Box loss is a six-condition subset. Latency uses the median of {len(timing)} run medians.",
             color="#445c71",fontsize=10)
    for fmt in ("png","pdf"):
        fig.savefig(root/("temporal."+fmt),dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
