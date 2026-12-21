"""Cross-check selected paired probes with local training classes and plot the trade-off."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_xrf_sitting import cohort, read, require, checked, REV, checksum, table, write_json, HERE
from masked_gcn_tcn import ReferenceGCNTCN


def paired(base, current, group):
    require(base.shape==current.shape==group.shape, "Unpaired windows")
    difference = current.astype(int)-base.astype(int)
    delta = np.array([difference[group==g].sum() for g in np.unique(group)])
    return dict(gained=int((difference>0).sum()), lost=int((difference<0).sum()),
                people_up=int((delta>0).sum()), people_down=int((delta<0).sum()),
                people_tied=int((delta==0).sum()))


def draw(out, pred):
    ink, teal, orange = "#153444", "#08776e", "#b44d1e"
    fig,axes = plt.subplots(1,2,figsize=(10,4.8))
    fig.subplots_adjust(top=.72,bottom=.22,wspace=.30,left=.085,right=.97)
    fig.text(.045,.90,"Why F confuses sitting with standing",fontsize=17,weight="bold",color=ink)
    fig.text(.045,.82,"Only the box-height input changes. The skeleton and all other features stay fixed.",
             fontsize=11,color=ink)
    for ax in axes:
        ax.set_ylim(-3,106)
        ax.set_yticks(range(0,101,25),[f"{k}%" for k in range(0,101,25)])
        ax.tick_params(length=0,pad=6,colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dfebef")
        ax.spines[:].set_visible(False)
    ax=axes[0]
    for arm,color in [("A",teal),("F",orange)]:
        y=[100*pred[k][arm].count(2)/112 for k in ("h_80","h_90","original","h_110","h_120")]
        ax.plot(range(5),y,color=color,marker="o",lw=2.5,label=arm)
        ax.text(2.16,y[2]-2,f"{arm}  {y[2]:.1f}%",color=color,weight="bold")
    ax.set_xticks(range(5),["−20%","−10%","Original","+10%","+20%"])
    ax.set_title("Sitting recall on XRF55  ·  n = 112",loc="left",fontsize=11,color=ink,weight="bold")
    with (out/"validation.csv").open(encoding="utf-8-sig") as f:
        controls={r["condition"]:r for r in csv.DictReader(f) if r["arm"]=="F" and r["truth"]=="Standing"}
    ax=axes[1]
    heights = [float(controls[k]["sitting_pct"]) for k in ("validation_h_90","validation_original","validation_h_110")]
    ax.set_ylim(0,16)
    ax.set_yticks(range(0,17,4),[f"{i}%" for i in range(0,17,4)])
    bars=ax.bar(["−10%","Original","+10%"],heights,width=.56,color=orange)
    ax.bar_label(bars,labels=[f"{v:.2f}%" for v in heights],padding=4,color=ink,weight="bold")
    ax.set_title("Standing misread as Sitting by F  ·  n = 2,062",loc="left",fontsize=11,color=ink,weight="bold")
    fig.text(.045,.055,"Left: seated development clips.   Right: standing windows from SAFER and UP-Fall validation.",
             fontsize=10,color=ink)
    for ext in ("png","pdf"):
        fig.savefig(out/("box_height."+ext),dpi=180)
    plt.close(fig)


@torch.inference_mode()
def run(out):
    proof=read(out/"verification.json")
    require(proof["status"]=="PASS" and proof["engine"]==REV and not proof["test_used"]
            and proof["passes"]==2 and proof["files"]["pass1.json"]==proof["files"]["pass2.json"],"Replay")
    for name,h in proof["files"].items():
        checked(out/name,h)
    for name,h in proof["snapshot"].items():
        checked(out/"snapshot"/name,h)
    for file in ("masked_gcn_tcn.py","baseline_model.py"):
        checked(HERE/file,proof["snapshot"][file])
    d=cohort()
    cfg=read(out/"snapshot"/"config.json")
    pred=read(out/"pass1.json")["conditions"]
    with np.load(out/"features.npz") as a:
        x,m,u,b=(a[k] for k in ("x","m","u","b"))
    require(np.array_equal(d["X"],x) and np.array_equal(d["motion"],m),"Cohort")
    torch.set_num_threads(2)
    rows=[]
    for arm,c in cfg["models"].items():
        state=torch.load(checked(c["weights"],c["weight_sha"]),map_location="cpu",weights_only=True)
        model=ReferenceGCNTCN()
        model.load_state_dict(state["state_dict"])
        model.eval()
        conditions={"original":(x,m), "tracked_both":(u,b)}
        for pct in (80,90,110,120):
            v=m.copy()
            v[:,:,3]*=pct/100
            conditions[f"h_{pct}"]=(x,v)
        for title,(pose,features) in conditions.items():
            scores=model(torch.from_numpy(pose),torch.from_numpy(features)).numpy()
            z=scores.argmax(1)
            require(np.array_equal(z,pred[title][arm]),"Prediction mismatch")
            base="A" if title=="original" else arm
            change=paired(np.array(pred["original"][base])==2,z==2,d["group"])
            rows.append(dict(arm=arm,condition=title,vs_original=base,
                        median_sit_minus_stand=float(np.median(scores[:,2]-scores[:,1])),**change))
    table(out/"paired_audit.csv",rows,list(rows[0]))
    draw(out,pred)
    files=["paired_audit.csv","box_height.png","box_height.pdf","verification.json"]
    write_json(out/"figure_receipt.json",dict(status="PASS",checked_predictions=len(rows)*len(x),
               script=checksum(Path(__file__)),files={n:checksum(out/n) for n in files}))
    print("PASS",len(rows)*len(x),"predictions",out)


if __name__=="__main__":
    run(Path(sys.argv[1]))
