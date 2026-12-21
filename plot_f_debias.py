"""Replay external predictions independently and plot the selected-model comparison."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_xrf_sitting import cohort, read, checked, checksum, write_json, require
from masked_gcn_tcn import ReferenceGCNTCN
from report_f_debias import decode, ARMS, rows


@torch.inference_mode()
def audit(out):
    proof=read(out/"verification.json")
    require(proof["status"]=="PASS" and not proof["test_used"],"Missing evaluation")
    for name,h in proof["files"].items():
        checked(out/name,h)
    receipt=read(checked(out/"inference_receipt.json",proof["inference"]))
    for name,h in receipt["files"].items():
        checked(out/name,h)
    cfg=read(checked(out/"snapshot/config.json",receipt["snapshot"]["config.json"]))
    pred=read(out/"inference.json")["predictions"]["xrf"]
    torch.set_num_threads(2)
    d=cohort()
    with np.load(checked(out/"inputs.npz",cfg["sha"])) as a:
        u,b=a["u"],a["b"]
    checks=0
    base,velocity=d["X"],d["motion"]
    tail=base.copy()
    tail[:,16:]=0
    for tag,m in cfg["models"].items():
        state=torch.load(checked(m["weights"],m["sha"]),map_location="cpu",weights_only=True)
        net=ReferenceGCNTCN().eval()
        net.load_state_dict(state["state_dict"])
        for name,x,v in (("clean",base,velocity),("tracked",u,b),("pose_tail_16",tail,velocity)):
            z=v.copy()
            if tag[:2] in ("F1","F3"):
                z[:,:,2:4]=0
            actual=net(torch.from_numpy(x),torch.from_numpy(z)).argmax(1).numpy()
            expected=decode(pred[name]["predictions"][tag],112)
            require(np.array_equal(actual,expected),tag+" CPU mismatch "+name)
            checks+=len(expected)
        x=u.copy()
        x[:,16:]=0
        z=b.copy()
        if tag[:2] in ("F1","F3"):
            z[:,:,2:4]=0
        actual=net(torch.from_numpy(x),torch.from_numpy(z)).argmax(1).numpy()
        r=read(out/"inference.json")["predictions"]["xrf_tracked"]["pose_tail_16"]
        require(np.array_equal(actual,decode(r["predictions"][tag],112)),"Tracked outage mismatch")
        checks+=len(actual)
    return checks


def draw(out):
    count=audit(out)
    data=rows(out/"overview.csv")
    arms=["F0   Original","F1   No size","F2   Mirror","F3   Both"]
    ink="#163541"
    fig,axes=plt.subplots(3,1,figsize=(11.7,10.8))
    fig.subplots_adjust(left=.15,right=.97,hspace=.81,bottom=.125,top=.825)
    fig.text(.035,.945,"How box size and mirroring affect action recognition",color=ink,
             fontsize=18,weight="bold")
    fig.text(.035,.905,"Selected checkpoints   /   Higher is better   /   Values in percent",
             color="#445e69",fontsize=11)
    for ax,scope,metric,title in [
            (axes[0],"XRF55","sit_recall","Sitting recall   ·   XRF55   /   112 windows with skeleton boxes"),
            (axes[1],"XRF55_tracked","sit_recall","Sitting recall   ·   XRF55   /   Same windows with RF-DETR + ByteTrack boxes"),
            (axes[2],"Combined","macro_f1","Three-class Macro-F1   ·   SAFER + UP-Fall   /   5,157 validation windows")]:
        cols=[("clean","Clean"),("random_mean","Random"),("random_50","Random 50%"),
              ("skeleton18","Pose (18)"),("pose_tail16","Tail 16"),("upper","Upper"),("lower","Lower")]
        cols.append(("both_tail16","Both tail 16"))
        lookup={r["arm"]:r for r in data if r["domain"]==scope and r["measure"]==metric}
        values=100*np.array([[float(lookup[arm][key]) for key,_ in cols] for arm in ARMS])
        ax.imshow(values,cmap="GnBu",vmin=0,vmax=100,aspect="auto")
        ax.set_yticks(range(4),arms)
        ax.set_xticks(range(len(cols)),[label for _,label in cols])
        ax.tick_params(length=0,pad=7,labeltop=True,labelbottom=False,colors=ink)
        ax.set_title(title,loc="left",fontsize=12,weight="bold",pad=14,color=ink)
        ax.spines[:].set_visible(False)
        for i,j in np.ndindex(values.shape):
            ax.text(j,i,f"{values[i,j]:.2f}",ha="center",va="center",fontsize=11,
                    weight="bold" if values[i,j]==values[:,j].max() else "normal",
                    color=ink if values[i,j]<68 else "white")
    fig.text(.035,.072,"Random averages 10–50% extra joint loss. Pose (18) averages full, upper and lower outages at two times and three durations.",fontsize=10,color=ink)
    fig.text(.035,.043,"Tail 16 removes all joints for the final 16 steps. Both tail 16 also removes box features. Each external cohort contains only sitting.",fontsize=10,color=ink)
    for ext in ("png","pdf"):
        fig.savefig(out/("f_debias."+ext),dpi=170)
    plt.close(fig)
    write_json(out/"plot_receipt.json",dict(status="PASS",cpu_predictions=count,
          script=checksum(Path(__file__)),files={n:checksum(out/n) for n in ("verification.json","f_debias.png","f_debias.pdf")}))
    print("PASS",count,"CPU predictions")


if __name__=="__main__":
    draw(Path(sys.argv[1]).resolve())
