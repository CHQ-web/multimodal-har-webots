"""Create paired summaries, per-joint retention traces and presentation figures."""
import argparse
from pathlib import Path
import numpy as np
import torch

from evaluate_fusion_j import ARMS, DOMAINS
from masked_gcn_tcn import ReferenceGCNTCN
from ost_fusion_gh.model import history
from ost_fusion_j.model import Memory
from real_data import checksum, table, write_json
from safer_quality import read,require

COLORS = ["#536982","#9294a1","#bd5824","#177f78","#533cab"]
LABELS = ["I","I+","J1","J2","J3"]


def summarize(rows):
    overview, paired = [], []
    for domain in DOMAINS:
        groups = {a:[r for r in rows if r["model"]==a and r["domain"]==domain] for a in ARMS}
        for arm, data in groups.items():
            outage = [r for r in data if r["kind"]=="outage" and r["frames"]]
            levels = [np.mean([r["macro_f1"] for r in data if r["extra_pct"]==p]) for p in range(0,51,10)]
            worst = min(outage,key=lambda r:r["macro_f1"])
            scores = {r["source"]+"_tail_"+str(r["frames"]):r["macro_f1"] for r in data
                      if r["position"]=="tail"}
            overview.append(dict(domain=domain,model=arm,clean=levels[0],random_mean=np.mean(levels),
                  random_50=levels[-1],outage_mean=np.mean([r["macro_f1"] for r in outage]),
                  worst=worst["macro_f1"],worst_case=f"{worst['source']}_{worst['position']}_{worst['frames']}",
                  **scores))
        for conditions in zip(*groups.values()):
            info = {k:conditions[0][k] for k in ("domain","kind","source","position","frames","extra_pct","seed")}
            scores = {r["model"]:r["macro_f1"] for r in conditions}
            pairs = [("J1","I"),("J2","J1"),("J2","I"),("J3","J2"),("J3","I"),("J3","Iplus")]
            delta = {f"{a}_minus_{b}_pp":100*(scores[a]-scores[b]) for a,b in pairs}
            paired.append(dict(**info,**scores,**delta))
    return overview,paired


@torch.inference_mode()
def retention(dst):
    cfg = read(dst/"snapshot/config.json")
    def checked_path(path,h):
        require(checksum(Path(path))==h,"Changed input")
        return Path(path)
    manifest = checked_path(cfg["I"]["manifest"],cfg["I"]["windows"])
    val = checked_path(manifest.with_name("validation.npz"),read(manifest)["splits"]["validation"]["sha256"])
    with np.load(val, allow_pickle=False) as data:
        x,m = (torch.from_numpy(data[k]).cuda() for k in ("X","motion"))
    rows = []
    for arm in ("J1","J2","J3"):
        c = cfg[arm]
        state = torch.load(checked_path(c["adapter"],c["adapter_sha"]),map_location="cpu",weights_only=True)
        # alpha uses only decay parameters and raw input signals, independent of F.
        net = Memory(ReferenceGCNTCN(),state["gate"],arm)
        net.restore(state)
        net.cuda().eval()
        for kind in ("pose","both"):
            z,b = x.clone(),m.clone()
            z[:,16:] = 0
            if kind=="both":
                b[:,16:] = 0
            joint_valid = z[:,15,:,3]>.5
            alphas = []
            for a,u in zip(z.split(256),b.split(256)):
                alphas.append(net.alpha(a,u,history(a)[0])[:,15:])
            alpha = torch.cat(alphas).double()
            require(bool((alpha[:,1:]<=alpha[:,:-1]+1e-6).all()),"Nonmonotonic decay")
            mask = joint_valid[:,None,:]
            sums = (alpha*mask).sum(0).cpu().numpy()
            count = joint_valid.sum(0).cpu().numpy()
            for frame,s in enumerate(sums):
                for j in range(18):
                    n = count[j] if j<17 else count.sum()
                    total = s[j] if j<17 else s.sum()
                    rows.append(dict(model=arm,source=kind,gap=frame,joint=j if j<17 else "all",
                                     n=int(n),retained=float(total/n)))
    return rows


def plot(dst,overview,trace,domain):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,axes = plt.subplots(2,2,figsize=(12,8.2))
    fig.subplots_adjust(left=.085,right=.965,top=.81,bottom=.124,wspace=.26,hspace=.55)
    fig.text(.065,.937,domain+" validation    /    Joint memory decay",fontsize=20,fontweight="bold")
    fig.text(.065,.89,"I   Original gate       I+   Gate continued       J1   Fixed decay       J2   Learned decay       J3   Joint training",
             fontsize=11,color="#394964")
    values = [r for r in overview if r["domain"]==domain]
    for ax,metric,title in [(axes[0,0],"outage_mean","30-condition mean"),(axes[0,1],"random_mean","Random loss, six levels")]:
        scores = [100*r[metric] for r in values]
        low = int(min(scores))-1
        ax.set_ylim(low,max(scores)+.65)
        for i,score in enumerate(scores):
            ax.plot([i,i],[low,score],color=COLORS[i],lw=2)
            ax.scatter(i,score,s=80,color=COLORS[i])
            ax.text(i,score+.14,f"{score:.2f}",ha="center",weight="bold",fontsize=10)
        ax.set_xticks(range(5),LABELS)
        ax.set_xlim(-.55,4.55)
        ax.set_title(title,loc="left",weight="bold",pad=10)
        ax.set_ylabel("Macro-F1 (%)")
    for ax,k,title in [(axes[1,0],"box","Box features missing at window end"),
                       (axes[1,1],"both","Both streams missing at window end")]:
        for i,r in enumerate(values):
            xx = [0,4,8,16,20,24,28]
            yy = [r["clean"]]+[r[f"{k}_tail_{v}"] for v in xx[1:]]
            ax.plot(xx,yy,color=COLORS[i],label=LABELS[i],marker=["o","x","v","s","D"][i],
                    lw=1.7,ms=4,ls="--" if i<2 else "-")
        ax.set_title(title,loc="left",weight="bold",pad=10)
        ax.set_xticks(xx)
        ax.set_ylim(.1,1.04)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set(xlabel="Consecutive frames missing",ylabel="Macro-F1")
        ax.axvspan(18,28,color="#e9eff7",zorder=-1)
    for ax in axes.flat:
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[1,1].legend(ncol=5,fontsize=9,frameon=False,loc="lower left",columnspacing=.8,handlelength=1.3)
    fig.text(.065,.025,"Shading marks the separate 20–28 frame stress test. Top panels use different vertical scales.",
             fontsize=10,color="#394964")
    for ext in ("png","pdf"):
        fig.savefig(dst/("ij_"+domain.lower()+"."+ext),dpi=145)
    plt.close(fig)
    if domain!="Combined":
        return
    fig,axes = plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    for ax,source,title in zip(axes,("pose","both"),("Skeleton missing","Both streams missing")):
        for j,arm in enumerate(ARMS[2:],2):
            data = [r["retained"] for r in trace if r["source"]==source and r["joint"]=="all" and r["model"]==arm]
            ax.plot(range(17),data,label=arm,color=COLORS[j],lw=2.2,marker=".",ms=6)
        ax.legend(frameon=False)
        ax.grid(alpha=.18)
        ax.set(xticks=range(0,17,4),title=title,xlabel="Consecutive frames missing",ylim=(0,1.04))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Mean retention before the I gate")
    fig.suptitle("Joints observed immediately before a 16-frame outage",weight="bold")
    fig.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(dst/("retention."+ext),dpi=145)
    plt.close(fig)


def main(dst):
    proof = read(dst/"verification.json")
    require(proof["status"]=="PASS" and proof["passes"]==2 and not proof["test_used"],"No replay")
    for k,h in {**proof["files"],**{"snapshot/"+k:v for k,v in proof["snapshot"].items()}}.items():
        require(checksum(dst/k)==h,"Changed evaluation "+k)
    require(checksum(Path(__file__).parent/"ost_fusion_j/model.py")==proof["snapshot"]["model.py"],"Changed network")
    torch.set_num_threads(1)
    overview,paired = summarize(read(dst/"results.json")["rows"])
    trace = retention(dst)
    for name,rows in [("overview",overview),("paired_effects",paired),("retention",trace)]:
        table(dst/(name+".csv"),rows,list(rows[0]))
    for d in DOMAINS:
        plot(dst,overview,trace,d)
    write_json(dst/"report_receipt.json",dict(source=checksum(Path(__file__)),
               files={p.name:checksum(p) for p in dst.iterdir() if p.suffix in (".csv",".png",".pdf")}))
    print("Reports",dst)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evaluation",type=Path)
    main(p.parse_args().evaluation.resolve())
