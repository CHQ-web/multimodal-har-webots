"""Summarise the frozen E/F/G/H results and trace the actual per-frame gate."""
import argparse
import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

from evaluate_fusion_efgh import ARMS, DOMAINS
from ost_fusion_gh.model import history, weights
from ost_occlusion.model import grid, outage
from real_data import checksum, table
from safer_quality import read, require


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def gate_trace(folder, records, arms):
    learned = "I" in arms
    dst = folder/("snapshots/I_outage" if learned else "snapshots/H_outage")
    require(checksum(dst/("history_model.py" if learned else "model.py"))==checksum(Path(__file__).parent/"ost_fusion_gh/model.py"),
            "Use the audited gate implementation")
    cfg = read(dst/"config.json")
    if learned:
        from ost_fusion_i.model import Gated, inputs
        from masked_gcn_tcn import ReferenceGCNTCN
        require(checksum(dst/"model.py")==checksum(Path(__file__).parent/"ost_fusion_i/model.py")
                and checksum(Path(cfg["gate"]))==cfg["gate_sha"],"Gate version changed")
        gate = Gated(ReferenceGCNTCN()).eval()
        gate.gate.load_state_dict(torch.load(cfg["gate"],map_location="cpu",weights_only=True)["gate"])
    manifest = Path(cfg["manifest"])
    src = manifest.with_name("validation.npz")
    require(checksum(manifest)==cfg["windows"] and
            checksum(src)==read(manifest)["splits"]["validation"]["sha256"],"Changed validation inputs")
    with np.load(src,allow_pickle=False) as f:
        x,m = f["X"],f["motion"]
    torch.set_num_threads(2)
    logs = []
    for source,pos,n in grid():
        z,b,start = outage(x,m,source,pos,n)
        h = hashlib.sha256(z)
        h.update(b)
        check = [r for r in records if (r["source"],r["position"],int(r["frames"]))==(source,pos,n)]
        require(len(check)==len(arms)*3 and all(r["input_sha256"]==h.hexdigest() for r in check),"Changed outage")
        _,age = history(torch.from_numpy(z))
        p,q = weights(age,torch.from_numpy(b))
        if learned:
            _,signals = inputs(torch.from_numpy(z),torch.from_numpy(b))
            means = gate.gains(signals).mean(0)
        for t in range(32):
            logs.append(dict(source=source,position=pos,frames=n,tick=t,inside=int(start<=t<start+n),
                observed=float((age[:,t]==0).float().mean()),held=float((age[:,t]>0).float().mean()),
                unknown=float((age[:,t]<0).float().mean()),box_observed=float(b[:,t,4].mean()),
                pose_weight=float(p[:,t].mean()),box_weight=float(q[:,t].mean()),
                neither=float(((p[:,t]+q[:,t])==0).float().mean())))
            if learned:
                logs[-1].update(H_pose_gain=2*logs[-1]["pose_weight"],H_box_gain=2*logs[-1]["box_weight"],
                                I_pose_gain=float(means[t,0]),I_box_gain=float(means[t,1]))
    table(folder/"weight_trace.csv",logs,list(logs[0]))


def summarize(folder,arms=ARMS):
    proof = read(folder/"verification.json")
    require(proof["status"]=="PASS" and proof["verified_claims"]==(2 if "I" in arms else 4)
            and not proof["test_used"],"Verify first")
    for f,digest in proof["files"].items():
        require(checksum(folder/f)==digest,"Changed file "+f)
    records = rows(folder/"outage.csv")
    gate_trace(folder,records,arms)
    z = {(r["domain"],r["model"],r["source"],r["position"],int(r["frames"])):float(r["macro_f1"])
         for r in records}
    j = {(r["domain"],r["model"],int(r["extra_pct"])):float(r["macro_f1"])
         for r in rows(folder/"random_summary.csv")}
    require(len(z)==93*len(arms) and len(j)==18*len(arms),"Incomplete scores")
    overview, paired = [], []
    for domain in DOMAINS:
        for arm in arms:
            s = [r for r in records if r["domain"]==domain and r["model"]==arm and int(r["frames"])]
            worst = min(s,key=lambda r:float(r["macro_f1"]))
            row = dict(domain=domain,model=arm,clean=j[domain,arm,0],
                    random_mean=np.mean([j[domain,arm,n] for n in range(0,51,10)]),
                    random_50=j[domain,arm,50],outage_mean=np.mean([float(r["macro_f1"]) for r in s]),
                    subject_acc=np.mean([float(r["subject_accuracy"]) for r in s]),
                    worst=float(worst["macro_f1"]),worst_case="_".join(worst[k] for k in ("source","position","frames")))
            for src in ("pose","upper","lower","box","both"):
                row[src] = np.mean([z[domain,arm,src,p,n] for p in ("middle","tail") for n in (4,8,16)])
                row[src+"_tail_16"] = z[domain,arm,src,"tail",16]
            overview.append(row)
        for src,pos,n in [("random","none",i) for i in range(0,51,10)]+list(grid())[1:]:
            v = {a:j[domain,a,n] if src=="random" else z[domain,a,src,pos,n] for a in arms}
            changes = {a+"_minus_"+b+"_pp":100*(v[a]-v[b]) for a,b in ("GF","HG","HF","HE","GE")}
            if "I" in arms:
                changes.update({"I_minus_"+a+"_pp":100*(v["I"]-v[a]) for a in ARMS})
            paired.append(dict(domain=domain,source=src,position=pos,frames=n if src!="random" else "",
                               extra_pct=n if src=="random" else "",**v,**changes))
    table(folder/"overview.csv",overview,list(overview[0]))
    table(folder/"paired_effects.csv",paired,list(paired[0]))
    return z,j,overview


def plot(folder):
    learned = (folder/"I_outage.json").is_file()
    arms = "EFGHI" if learned else ARMS
    z,j,overview = summarize(folder,arms)
    for domain in DOMAINS:
        fig, axes = plt.subplots(2,2,figsize=(12.8,8.6))
        for ax,src,title in zip(axes.flat[:3],("random","pose","both"),
                       ("Random joint loss","Final frames without pose","Final frames without either stream")):
            for a,label,color,marker in zip(arms,("E   Blocks","F   Joint + block","G   F + history","H   Fixed gate","I   Learned gate"),
                                          ("#276494","#bc6427","#008074","#784290","#ce3552"),"os^DP"):
                xs = list(range(0,51,10)) if src=="random" else [0,4,8,16]
                ys = [j[domain,a,i] if i==0 or src=="random" else z[domain,a,src,"tail",i] for i in xs]
                ax.plot(xs,ys,marker=marker,color=color,lw=2,label=label,markersize=5)
            ax.set_xticks(xs)
            ax.set_title(title,loc="left",weight="bold",pad=10)
            ax.set_xlabel("Visible joints removed (%)" if src=="random" else "Consecutive missing frames")
            ax.set_ylabel("Macro-F1")
            ax.set_ylim(0,1.04)
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.grid(axis="y",color="#dce3ea")
            ax.spines[["top","right"]].set_visible(False)
        ax = axes[1,1]
        fields = ["pose","upper","lower","box","both","outage_mean","worst"]
        scores = np.array([[100*r[k] for r in overview if r["domain"]==domain] for k in fields])
        ax.imshow(scores,cmap="Blues",vmin=0,vmax=105,aspect="auto")
        ax.set_xticks(range(len(arms)),list(arms),weight="bold")
        ax.set_yticks(range(7),["All joints","Upper body","Lower body","Box features","Both streams",
                               "30-condition mean","Worst condition"])
        ax.tick_params(length=0,pad=6)
        ax.axhline(4.5,color="white",lw=3)
        ax.spines[:].set_visible(False)
        ax.set_title("Contiguous loss   /   Macro-F1 (%)",weight="bold",loc="left",pad=10)
        for i,row in enumerate(scores):
            for k,v in enumerate(row):
                ax.text(k,i,f"{v:.2f}",ha="center",va="center",fontsize=10,
                        color="white" if v>64 else "#102e45",weight="bold" if v==row.max() else "normal")
        fig.suptitle(domain+" validation    /    Joint history and feature weighting",fontsize=17,weight="bold",y=.98)
        fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=len(arms),loc="upper center",bbox_to_anchor=(.5,.94),
                   frameon=False,fontsize=10)
        fig.text(.055,.022,("G, H and I share the F backbone. " if learned else "G and H share the frozen F checkpoint. ")+
                 "Random loss uses five masks per nonzero level. "
                 "Each outage type averages two positions and three lengths.",color="#354b60",fontsize=10)
        fig.tight_layout(rect=(.01,.05,.99,.89),w_pad=3,h_pad=2)
        for ext in ("png","pdf"):
            fig.savefig(folder/(arms.lower()+"_"+domain.lower()+"."+ext),dpi=150)
        plt.close(fig)
    print("Verified reports",folder)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    plot(parser.parse_args().folder.resolve())
