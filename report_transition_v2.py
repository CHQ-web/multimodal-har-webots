"""Visual summaries of paired confirmation times on continuous SAFER validation video."""
import argparse
from pathlib import Path

import numpy as np

from real_data import checksum,table,write_json
from safer_quality import read,require
from transition_metrics import trace_rows,paired,summarize

ARMS = ("Iplus","J2","J3")
NAMES = ("I+","J2","J3")
POLICIES = ("hold","cut")
COLORS = ("#095e89","#bf4d26")


def slower_cases(data,events):
    """Identify the final blocking prediction in the three ticks that confirmed the reset arm."""
    output = []
    for key,hold in data.items():
        event,seed,model,source,n,policy = key
        if policy!="hold" or not n or hold["kind"]!="switch":
            continue
        cut = data[(*key[:-1],"cut")]
        if hold["grid_ms"]<=cut["grid_ms"]:
            continue
        t = cut["confirm_tick"]
        seq = hold["predictions"][1:]
        block = max(j for j in range(t-2,t+1) if int(seq[j])!=hold["target"])
        output.append(dict(event=event,scene=events[event]["scene"],start_ms=events[event]["start"],
                      action=hold["action"],seed=seed,model=model,source=source,frames=n,
                      delta_ms=hold["grid_ms"]-cut["grid_ms"],timeout=1-hold["confirmed"],
                      cut_confirm_tick=t,hold_confirm_tick=hold["confirm_tick"],blocking_tick=block,
                      blocking_label=seq[block],error_type="old" if int(seq[block])==hold["old"] else "third",
                      hold_predictions=seq,cut_predictions=cut["predictions"][1:]))
    return output


def curves(traces):
    rows = []
    for kind in ("switch","stable"):
        for arm in ARMS:
            for policy in POLICIES:
                group = [r for r in traces if r["frames"] and r["kind"]==kind
                         and r["model"]==arm and r["policy"]==policy]
                for metric,n in (("confirm_tick",32),("recovery_tick",24)):
                    times = np.array([r[metric] if r[metric] is not None else n for r in group])
                    for t in range(n):
                        rows.append(dict(kind=kind,model=arm,policy=policy,metric=metric,ms=t*40,
                                         cumulative_pct=100*(times<=t).mean(),pairs=len(group)))
    return rows


def plot_curves(dst,data):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,axes = plt.subplots(2,3,figsize=(13,7.8),sharey=True)
    fig.subplots_adjust(left=.115,right=.957,bottom=.145,top=.79,wspace=.15,hspace=.32)
    fig.text(.045,.935,"SAFER    /    When does the new action become stable?",weight="bold",
             color="#172c46",fontsize=19)
    fig.text(.045,.883,"A decision requires three correct predictions in a row. Each curve includes all eligible transitions.",
             color="#425b70",fontsize=11)
    for col,arm in enumerate(ARMS):
        for row,metric in enumerate(("confirm_tick","recovery_tick")):
            ax = axes[row,col]
            for i,policy in enumerate(POLICIES):
                s = [r for r in data if r["kind"]=="switch" and r["model"]==arm and
                     r["policy"]==policy and r["metric"]==metric]
                ax.step([r["ms"] for r in s],[r["cumulative_pct"] for r in s],
                        where="post",color=COLORS[i],lw=2.1,linestyle="--" if i else "-",
                        label=("Keep joint history","Reset at gap")[i])
            ax.set_ylim(0,102)
            ax.yaxis.set_major_formatter(PercentFormatter(100))
            ax.set_xlim(0,1240 if not row else 920)
            ax.set_xticks(range(0,1201,300) if not row else range(0,901,225))
            ax.grid(axis="y",alpha=.22)
            ax.spines[["top","right"]].set_visible(False)
            if not col:
                ax.set_ylabel("Confirmed" if not row else "Reconfirmed")
            if not row:
                ax.set_title(NAMES[col],fontweight="bold",fontsize=13)
            ax.set_xlabel("Time since target onset (ms)" if not row else "Time since inputs returned (ms)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),frameon=False,loc="lower center",ncol=2,
               bbox_to_anchor=(.5,.035))
    fig.text(.5,.021,"Model grid at 25 Hz. Equal weight per event, gap condition and training seed. Reconfirmation restarts the count at return.",
             ha="center",fontsize=9,color="#425b70")
    for ext in ("png","pdf"):
        fig.savefig(dst/("confirmation."+ext),dpi=145)
    plt.close(fig)


def plot_matrix(dst,summary):
    from matplotlib import pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    fig,axes = plt.subplots(1,2,figsize=(12.5,7.8))
    fig.subplots_adjust(left=.22,right=.95,bottom=.17,top=.79,wspace=.15)
    fig.text(.045,.938,"Paired effect of keeping historical joints",weight="bold",color="#172c46",fontsize=20)
    fig.text(.045,.885,"Mean delay in ms compared with resetting at the gap. Orange indicates a slower response.",
             color="#425b70",fontsize=11)
    by = {(r["group"],r["level"],r["model"]):r for r in summary if r["kind"]=="switch"}
    conditions = [(s+str(n),f"{label}   /   {n} frames") for s,label in [("pose","Pose"),("both","Both")] for n in (4,8,16)]
    keys = [("condition",k,l) for k,l in conditions]+[("all","all","All transitions")]
    keys += [("action",a,a.replace("->"," to ")+f"   ({by['action',a,'J2']['events']})")
             for a in sorted({k for g,k,_ in by if g=="action"})]
    arrays = [np.array([[by[g,k,a][m] for a in ARMS] for g,k,_ in keys])
              for m in ("delta_grid_ms","delta_recheck_ms")]
    lim = max(abs(np.stack(arrays)).max(),1)
    for i,ax in enumerate(axes):
        z = arrays[i]
        ax.imshow(z,cmap="RdBu_r",norm=TwoSlopeNorm(0,vmin=-lim,vmax=lim),aspect="auto")
        ax.set_xticks(range(3),NAMES)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(keys)),[l for _,_,l in keys] if i==0 else [""]*len(keys))
        ax.tick_params(length=0,pad=8)
        ax.set_title(("New action confirmation","Reconfirmation after return")[i],weight="bold",pad=14)
        ax.spines[:].set_visible(False)
        for boundary in (5.5,6.5):
            ax.axhline(boundary,lw=2.6,c="white")
        for r,c in np.ndindex(z.shape):
            v = z[r,c]
            ax.text(c,r,f"{v:+.1f}" if abs(v)>=.05 else "0.0",ha="center",va="center",
                    color="white" if abs(v)>.56*lim else "#10283d",weight="bold" if r==6 else "normal")
    fig.text(.045,.092,"Pose = all joints missing. Both = joints and box motion missing. Parentheses show the number of distinct annotated transitions.",
             fontsize=9.5,color="#425b70")
    fig.text(.045,.05,"Unconfirmed observations count as 1,280 ms from target onset or 960 ms from return. Blue indicates a faster response.",
             fontsize=9.5,color="#425b70")
    for ext in ("png","pdf"):
        fig.savefig(dst/("paired_delay."+ext),dpi=145)
    plt.close(fig)


def plot_example(dst,data,events):
    """Select the event with the largest J2 mean delay, then its most affected condition."""
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    from statistics import mean
    from collections import defaultdict
    effects = defaultdict(list)
    for r in paired(data):
        if r["kind"]=="switch" and r["model"]=="J2":
            effects[r["event"],r["source"],r["frames"]].append((r["seed"],r["delta_grid_ms"]))
    pooled = defaultdict(list)
    for k,v in effects.items():
        pooled[k[0]].extend(delta for _,delta in v)
    worst = max(pooled,key=lambda e:mean(pooled[e]))
    key = max((k for k in effects if k[0]==worst),key=lambda k:mean(z[1] for z in effects[k]))
    event,source,n = key
    seed = min(s for s,v in effects[key])
    actions = {0:"Walking",1:"Standing",2:"Sitting"}
    meta = events[event]
    title = actions[meta["old"]]+" to "+actions[meta["new"]]
    fig,ax = plt.subplots(figsize=(12,4.6))
    fig.subplots_adjust(left=.19,right=.95,top=.68,bottom=.29)
    fig.text(.04,.89,f"J2   /   {title}    ·    Event {event}",fontsize=19,weight="bold",color="#172c46")
    kind = "Pose" if source=="pose" else "Pose and box"
    fig.text(.04,.798,f"{kind} missing for {n} frames centered on the boundary. Input returns at +{20*n} ms. Training seed {seed}.",
             fontsize=11,color="#425b70")
    palette = ["#35568c","#13927f","#bc6029"]
    for j,p in enumerate(POLICIES):
        r = data[event,seed,"J2",source,n,p]
        ax.bar(np.arange(32)*40,.48,width=38,bottom=j-.24,
               color=[palette[int(z)] for z in r["predictions"][1:]])
        if r["confirmed"]:
            ax.scatter([r["grid_ms"]],[j],s=58,color="white",edgecolors="#142339",zorder=4)
            ax.text(r["grid_ms"],j-.34,str(r["grid_ms"])+" ms",ha="center",color="#142339",fontsize=10,weight="bold")
    ax.set_xlim(-20,1260)
    ax.set_ylim(1.55,-.8)
    ax.set_yticks([0,1],["Keep joint history","Reset at gap"])
    ax.set_xlabel("Time since the first target sample (ms)")
    ax.set_xticks(np.arange(0,1241,160))
    ax.axvspan(-20,20*n-20,color="#e2eaf2",zorder=-2)
    ax.axvline(20*n-20,color="#4e6275",ls="--",lw=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8)
    fig.legend(handles=[Patch(facecolor=palette[k],label=v) for k,v in actions.items() if k in (meta["old"],meta["new"])],
               loc="lower left",bbox_to_anchor=(.033,.092),frameon=False,ncol=3)
    fig.text(.04,.05,"Dots mark the third consecutive correct prediction. The example was selected for high delay and does not represent the average.",
             fontsize=9.7,color="#425b70")
    for ext in ("pdf","png"):
        fig.savefig(dst/("example."+ext),dpi=145)
    plt.close(fig)
    print("Example",key,effects[key])


def main(dst):
    import matplotlib
    matplotlib.use("Agg")
    proof = read(dst/"verification.json")
    require(proof["passes"]==2 and proof["status"]=="PASS" and not proof["test_used"],"Incomplete replay")
    for file,h in proof["files"].items():
        require(checksum(dst/file)==h,"Result changed")
    require(checksum(dst/"snapshot/config.json")==proof["snapshot"]["config.json"]
            and checksum(Path(__file__).parent/"transition_metrics.py")==proof["snapshot"]["transition_metrics.py"],
            "Scoring changed")
    events = read(dst/"events.json")
    result = read(dst/"predictions.json")
    data = trace_rows(result,events,read(dst/"snapshot/config.json")["models"])
    pairs = list(paired(data))
    groups = read(dst/"summary.json")
    slow = slower_cases(data,events)
    require(len(slow)==sum(r["delay_slower"] for r in groups if r["group"]=="all"
                          and r["kind"]=="switch"),"Missing slower episodes")
    if slow:
        table(dst/"slower_cases.csv",slow,list(slow[0]))
    event_stats = []
    for e in events:
        for arm in ARMS:
            s = [r for r in pairs if r["event"]==e["event"] and r["model"]==arm]
            require(len(s)==30,"Missing pairs")
            event_stats.append(dict(**e,model=arm,**summarize(s)))
    curve = curves(list(data.values()))
    table(dst/"cumulative.csv",curve,list(curve[0]))
    table(dst/"by_event.csv",event_stats,list(event_stats[0]))
    plot_curves(dst,curve)
    plot_matrix(dst,groups)
    plot_example(dst,data,events)
    files = [p for p in dst.iterdir() if p.suffix in (".pdf",".png") or p.name in ("by_event.csv","cumulative.csv","slower_cases.csv")]
    write_json(dst/"report_receipt.json",dict(driver=checksum(Path(__file__)),files={p.name:checksum(p) for p in files}))
    print("Report",dst)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    main(p.parse_args().run.resolve())
