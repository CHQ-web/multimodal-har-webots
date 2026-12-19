"""Paired estimates and figures for I+, J2 and J3, without test inputs."""
import argparse
from pathlib import Path
from statistics import mean
import hashlib
import torch

from fusion_seed_stats import summarize, DOMAINS, ARM_NAMES
from real_data import checksum, table, write_json
from safer_quality import read, require
from train_fusion_j_seeds import REFERENCE, SEEDS
from ost_fusion_gh.model import history
from ost_fusion_j.model import Memory
from masked_gcn_tcn import ReferenceGCNTCN

COLORS = {"Iplus":"#08766e","J2":"#c4521d"}
LABEL = {"Iplus":"I+","J2":"J2","J3":"J3"}
DETAILS = [("outage_mean","30 outages"),("random_mean","Random loss"),
           ("clean","Original input"),("outage_minus_clean","Outages minus original"),
           ("worst","Worst of 30"),("both_tail_16","Both missing, 16 frames"),
           ("extended_mean","Long outages, 9 cases")]


@torch.inference_mode()
def inspect_adapters(dst):
    """Hash actual trainable tensors, excluding stored epoch and container metadata.
    Report retention independently of the subsequent I gate, as in the I/J report.
    """
    import numpy as np
    configs = read(dst/"snapshot/config.json")
    first = configs[0]
    manifest = Path(first["manifest"])
    val = manifest.with_name("validation.npz")
    require(checksum(manifest)==first["windows"] and
            checksum(val)==read(manifest)["splits"]["validation"]["sha256"],"Validation changed")
    with np.load(val,allow_pickle=False) as f:
        x,m = (torch.from_numpy(f[k]).cuda() for k in ("X","motion"))
    x[:,16:] = 0
    visible = x[:,15,:,3]>.5
    nets, records, seen = {}, [], set()
    for c in configs:
        w = Path(c["adapter"])
        require(checksum(w)==c["adapter_sha"],"Weights changed")
        state = torch.load(w,map_location="cpu",weights_only=True)
        arm,seed = c["group"],c["training_seed"]
        fingerprint = hashlib.sha256()
        for part in {"Iplus":["gate"],"J2":["decay"],"J3":["gate","decay"]}[arm]:
            for name,t in sorted(state[part].items()):
                fingerprint.update(name.encode())
                fingerprint.update(t.contiguous().numpy())
        key = fingerprint.hexdigest()
        require(key not in seen,"Repeated trainable state")
        seen.add(key)
        records.append(dict(model=arm,training_seed=seed,tensor_sha256=key))
        if arm!="Iplus":
            net = Memory(ReferenceGCNTCN(),state["gate"],arm)
            net.restore(state)
            nets[arm,seed] = net.cuda().eval()
    for source in ("pose","both"):
        if source=="both":
            m[:,16:] = 0
        sums = {key:torch.zeros((),device="cuda",dtype=torch.float64) for key in nets}
        for a,b,v in zip(x.split(256),m.split(256),visible.split(256)):
            held,_ = history(a)
            for key,net in nets.items():
                sums[key].add_((net.alpha(a,b,held)[:,-1]*v).sum(dtype=torch.float64))
        n = int(visible.sum())
        for row in records:
            key = (row["model"],row["training_seed"])
            row["joint_observations"] = n
            row[source+"_retained_pct"] = float(sums[key])*100/n if key in nets else 100.
    return records


def figure(dst, contrasts, individual, domain):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2,2,figsize=(12,8.7),gridspec_kw={"height_ratios":[1,1.23]})
    fig.subplots_adjust(top=.804,bottom=.139,left=.224,right=.944,wspace=.24,hspace=.46)
    fig.text(.055,.94,domain+" validation    /    Does J3 improve consistently?",fontsize=19,
             fontweight="bold",color="#1B2736")
    fig.text(.055,.895,"Differences in Macro-F1, percentage points. Positive values favor J3.",
             fontsize=12,color="#374c63")
    rows = [r for r in individual if r["domain"]==domain and r["metric"]=="outage_mean"]
    stats = {(r["metric"],r["control"]):r for r in contrasts if r["domain"]==domain}
    top = [r["J3_minus_"+b+"_pp"] for r in rows for b in COLORS]
    bottom = [stats[k,b][q] for k,_ in DETAILS for b in COLORS for q in ("lo95_pp","hi95_pp")]
    for i,b in enumerate(COLORS):
        col = COLORS[b]
        ax = axes[0,i]
        ax.set_title("J3 minus "+LABEL[b],loc="left",color=col,fontweight="bold",pad=12)
        vals = [r["J3_minus_"+b+"_pp"] for r in rows]
        span = max(max(top+[0])-min(top+[0]),.05)
        ax.set_xlim(min(top+[0])-.26*span,max(top+[0])+.26*span)
        for j,v in enumerate(vals):
            ax.plot([0,v],[j,j],color=col,lw=2)
            ax.scatter(v,j,color=col,s=35,zorder=3)
            ax.annotate(f"{v:+.3f}",(v,j),xytext=(8 if v>=0 else -8,0),textcoords="offset points",
                        va="center",ha="left" if v>=0 else "right",fontsize=9.2,color=col)
        ax.set_ylim(4.6,-.6)
        ax.set_yticks(range(5),[str(r["training_seed"]) for r in rows] if i==0 else [""]*5)
        if not i:
            ax.set_ylabel("Training seed",labelpad=14)
        ax = axes[1,i]
        ax.set_title("Mean difference and 95% interval",loc="left",fontsize=11,pad=11)
        extent = max(max(abs(v) for v in bottom),.05)*1.13
        ax.set_xlim(-extent,extent)
        for j,(k,name) in enumerate(DETAILS):
            r = stats[k,b]
            ax.plot([r["lo95_pp"],r["hi95_pp"]],[j,j],color=col,lw=2)
            ax.scatter(r["delta_pp"],j,color=col,s=38,zorder=3)
        ax.set_ylim(len(DETAILS)-.5,-.5)
        ax.set_yticks(range(len(DETAILS)),[t for _,t in DETAILS] if i==0 else [""]*len(DETAILS))
    for ax in axes.flat:
        ax.axvline(0,color="#55687c",lw=1.1,ls="--",zorder=0)
        ax.grid(axis="x",color="#e2e7ed",lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7,labelsize=10)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.spines[:].set_visible(False)
    fig.text(.055,.064,"Top: mean over 30 outages for each training seed. Bottom: paired t intervals across five seeds, no multiplicity adjustment.",
             fontsize=9.5,color="#435875")
    fig.text(.055,.034,"All runs use the same validation windows and parent weights. The intervals describe training variation only.",
             fontsize=9.5,color="#435875")
    for ext in ("pdf","png"):
        fig.savefig(dst/("seed_effects_"+domain.lower()+"."+ext),dpi=140)
    plt.close(fig)


def by_condition(rows):
    """Average evaluation masks within a seed before comparing model pairs."""
    buckets = {}
    for r in rows:
        key = tuple(r[k] for k in ("domain","kind","source","position","frames","extra_pct"))
        buckets.setdefault(key,{}).setdefault((r["training_seed"],r["model"]),[]).append(r["macro_f1"]*100)
    records = []
    for key,group in buckets.items():
        vals = {a:[mean(group[s,a]) for s in SEEDS] for a in ARM_NAMES}
        record = dict(zip(("domain","kind","source","position","frames","extra_pct"),key))
        record.update({a:mean(v) for a,v in vals.items()})
        for b in COLORS:
            delta = [x-y for x,y in zip(vals["J3"],vals[b])]
            record["J3_minus_"+b+"_pp"] = mean(delta)
            record["J3_wins_vs_"+b] = sum(v>0 for v in delta)
        records.append(record)
    return records


def report(dst):
    torch.set_num_threads(1)
    proof = read(dst/"verification.json")
    require(proof["status"]=="PASS" and proof["passes"]==2 and not proof["test_used"]
            and checksum(dst.parent/"plan.json")==proof["plan"],"Verification failed")
    for name,h in proof["files"].items():
        require(checksum(dst/name)==h,"Evaluation changed")
    require(checksum(dst/"snapshot/config.json")==proof["snapshot"]["config.json"]
            and checksum(Path(__file__).parent/"ost_fusion_j/model.py")==proof["snapshot"]["model.py"],
            "Snapshot changed")
    rows = read(dst/"results.json")["rows"]
    per_seed,summary,contrasts,individual = summarize(rows,SEEDS)
    for r in per_seed:
        tag = str(r["training_seed"])
        folder = REFERENCE if r["training_seed"]==SEEDS[0] else dst.parent/tag
        receipt = folder/"receipt.json"
        name = r["model"]+"/metrics.json"
        require(checksum(receipt)==proof["training"][tag] and checksum(folder/name)==read(receipt)[name],
                "Training record changed")
        metrics = read(folder/name)
        r.update(best_epoch=metrics["best_epoch"],checkpoint_sha256=metrics["checkpoint_sha256"])
    require(abs(mean(r["outage_mean"] for r in per_seed if r["model"]=="J3" and r["domain"]=="Combined")
                -100*read(dst/"results.json")["J3_outage"])<1e-10,"Primary score mismatch")
    for name,data in (("per_seed",per_seed),("summary",summary),("paired",contrasts),
                      ("differences",individual),("conditions",by_condition(rows)),
                      ("adapters",inspect_adapters(dst))):
        table(dst/(name+".csv"),data,list(data[0]))
    for d in DOMAINS:
        figure(dst,contrasts,individual,d)
    write_json(dst/"report_receipt.json",dict(sources={f:checksum(Path(__file__).with_name(f)) for f in
               ("fusion_seed_stats.py","report_fusion_j_seeds.py")},files={p.name:checksum(p)
               for p in dst.iterdir() if p.suffix in (".csv",".png",".pdf")}))
    print("Reports",dst)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evaluation",type=Path)
    report(p.parse_args().evaluation.resolve())
