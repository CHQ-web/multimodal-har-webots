"""Verified matched A/C/E/F performance tables and figures."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from real_data import checksum, table
from safer_quality import read, require

ARMS = "ACEF"
LABELS = ("A   Baseline", "C   Random joints", "E   Temporal blocks", "F   Blocks + random joints")
COLORS = ("#325d91","#c45921","#008578","#783a8e")
DOMAINS = ("Combined", "SAFER", "UP-Fall")
SOURCES = ("pose","upper","lower","box","both")


def rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def gather(folder):
    proof = read(folder/"verification.json")
    require(proof["status"]=="PASS" and proof["verified_claims"]==4 and not proof["test_used"],
            "Run Open-ScientistTwo replay first")
    for name,digest in proof["files"].items():
        require(checksum(folder/name)==digest,"Modified results "+name)
    cfg = read(folder/"config.json")
    fit = Path(cfg["training"])
    require(checksum(fit/"receipt.json")==proof["training_receipt"],"Training receipt changed")
    for name,digest in read(fit/"receipt.json").items():
        require(checksum(fit/name)==digest,"Changed training artifact "+name)
    claims = {c["label"]:c["value"] for c in read(folder/"claims.json")}
    joint = rows(folder/"random_summary.csv")
    outage = rows(folder/"outage.csv")
    j = {(r["domain"],r["model"],int(r["extra_pct"])):float(r["macro_f1"]) for r in joint}
    b = {(r["domain"],r["model"],r["source"],r["position"],int(r["frames"])):float(r["macro_f1"])
         for r in outage}
    require(len(j)==72 and len(b)==372,"Missing or repeated conditions")
    overview,paired = [],[]
    for domain in DOMAINS:
        for arm in ARMS:
            clean = j[domain,arm,0]
            require(clean==b[domain,arm,"clean","none",0],"Clean baseline")
            curve = [j[domain,arm,i] for i in range(0,51,10)]
            conditions = [r for r in outage if r["domain"]==domain and r["model"]==arm and int(r["frames"])]
            worst = min(conditions,key=lambda r:float(r["macro_f1"]))
            row = dict(domain=domain,model=arm,clean=clean,random_50=curve[-1],
                       random_mean_6=np.mean(curve),random_mean_5=np.mean(curve[1:]),
                       outage_mean_30=np.mean([float(r["macro_f1"]) for r in conditions]),
                       outage_subject_accuracy=np.mean([float(r["subject_accuracy"]) for r in conditions]),
                       worst=float(worst["macro_f1"]),worst_case="_".join(worst[k] for k in ("source","position","frames")))
            for source in SOURCES:
                row[source] = np.mean([b[domain,arm,source,pos,n] for pos in ("middle","tail") for n in (4,8,16)])
                row[source+"_tail_16"] = b[domain,arm,source,"tail",16]
            row["pose_middle_16"] = b[domain,arm,"pose","middle",16]
            if domain=="Combined" and arm in "EF":
                require(abs(row["random_mean_6"]-claims[arm+"_random"])<1e-12 and
                        abs(row["outage_mean_30"]-claims[arm+"_outage"])<1e-12,"Unmatched claims")
            overview.append(row)
        for src,pos,n in [("random","none",i) for i in range(0,51,10)] + [
                (k,p,num) for k in SOURCES for p in ("middle","tail") for num in (4,8,16)]:
            values = {a:(j[domain,a,n] if src=="random" else b[domain,a,src,pos,n]) for a in ARMS}
            deltas = {a+"_minus_"+base+"_pp":100*(values[a]-values[base])
                      for a,base in ("EA","EC","FA","FC","FE")}
            paired.append(dict(domain=domain,source=src,position=pos,frames=n if src!="random" else "",
                               extra_pct=n if src=="random" else "",**values,**deltas))
    table(folder/"overview.csv",overview,list(overview[0]))
    table(folder/"paired_effects.csv",paired,list(paired[0]))
    return j,b,overview


def plot(folder):
    j,b,overview = gather(folder)
    for domain in DOMAINS:
        scores = [r for r in overview if r["domain"]==domain]
        fig, axes = plt.subplots(2,2,figsize=(12.8,8.6))
        for arm,color,label,marker in zip(ARMS,COLORS,LABELS,"os^D"):
            for ax,name in zip(axes.flat[:3],("random","middle","tail")):
                if name=="random":
                    x = list(range(0,51,10))
                    y = [j[domain,arm,i] for i in x]
                else:
                    x = [0,4,8,16]
                    y = [j[domain,arm,0]]+[b[domain,arm,"pose",name,n] for n in x[1:]]
                ax.plot(x,y,lw=2,marker=marker,markersize=5,color=color,label=label)
                ax.set_xticks(x)
                ax.set_xlabel("Visible joints removed (%)" if name=="random" else "Consecutive frames without pose")
        for ax,title in zip(axes.flat[:3],("Random joint loss","Full pose loss   /   Middle","Full pose loss   /   End")):
            ax.set_title(title,loc="left",weight="bold",pad=10)
            ax.set_ylabel("Macro-F1")
            ax.set_ylim(0,1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.grid(axis="y",color="#dce3ea")
            ax.spines[["top","right"]].set_visible(False)
        ax = axes[1,1]
        fields = (*SOURCES,"outage_mean_30","worst")
        vals = np.array([[r[k]*100 for r in scores] for k in fields])
        ax.imshow(vals,cmap="Blues",vmin=0,vmax=105,aspect="auto")
        ax.set_xticks(range(4),list(ARMS),weight="bold")
        ax.set_yticks(range(len(fields)),["All joints","Upper body","Lower body","Box features",
                      "Both streams","30-condition mean","Worst condition"])
        ax.tick_params(length=0,pad=6)
        ax.axhline(4.5,color="white",lw=3)
        ax.spines[:].set_visible(False)
        ax.set_title("Contiguous loss   /   Macro-F1 (%)",weight="bold",loc="left",pad=10)
        for i,row in enumerate(vals):
            for k,v in enumerate(row):
                ax.text(k,i,f"{v:.2f}",ha="center",va="center",fontsize=10,
                        color="white" if v>64 else "#102e45",weight="bold" if v==row.max() else "normal")
        fig.suptitle(domain+" validation    /    GCN-TCN augmentation comparison",fontsize=17,weight="bold",y=.98)
        fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=4,loc="upper center",bbox_to_anchor=(.5,.94),
                   frameon=False,fontsize=10)
        fig.text(.055,.022,"One training seed per model. Random loss uses five masks per nonzero level. "
                 "Each outage type averages two positions and three lengths.",color="#354b60",fontsize=10)
        fig.tight_layout(rect=(.01,.05,.99,.89),w_pad=3,h_pad=2)
        for ext in ("png","pdf"):
            fig.savefig(folder/("acef_"+domain.lower()+"."+ext),dpi=150)
        plt.close(fig)
    print("Verified outputs",folder)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    plot(p.parse_args().folder)
