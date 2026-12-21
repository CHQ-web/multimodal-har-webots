"""Diagnose persistent Sitting after an annotated stand-up and compare exact counterfactuals."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys
from repeat_k import t,ARMS
from transition_metrics import trace_rows,paired,confirm,summarize


def persistence(p):
    # Consecutive old predictions from the first tick back, over the common 24-tick follow-up.
    return next((i for i,v in enumerate(p[:24]) if v!=2),24)


def analyze(folder):
    proof=t.read(folder/"verification.json")
    t.require(proof["status"]=="PASS" and proof["passes"]==2 and not proof["test_used"],"Receipt")
    for name,h in proof["files"].items():
        t.checked(folder/name,h)
    cfg=t.read(t.checked(folder/"snapshot/config.json",proof["snapshot"]["config.json"]))
    pred=t.read(folder/"predictions.json")
    events=t.read(folder/"events.json")
    data=trace_rows(pred,events,cfg["models"])
    rows=list(paired(data))
    base={}
    for c in pred["conditions"]:
        for m,labels in zip(cfg["models"],c["base"],strict=True):
            for e,l in zip(events,labels,strict=True):
                base[e["event"],m["training_seed"],m["group"],c["source"],c["frames"]]=l[1:]
    for r in rows:
        key=tuple(r[k] for k in ("event","seed","model","source","frames"))
        y=data[(*key,"hold")]["target"]
        b=base[key]
        r["base_ms"]=40*confirm(b,y,32)
        r["base_recheck"]=40*confirm(b[r["frames"]//2:],y,24)
        r["base_clean"]=40*confirm(base[(*key[:3],"clean",0)],y,32)
    focus=[r for r in rows if r["action"]=="Sitting->Standing"]
    for r in focus:
        key=tuple(r[k] for k in ("event","seed","model","source","frames"))
        for tag in ("hold","cut","off","base"):
            seq=base[key] if tag=="base" else list(map(int,data[(*key,tag)]["predictions"][1:]))
            post=seq[r["frames"]//2:]
            r[tag+"_persistence"]=persistence(post)*40
            r[tag+"_sit8"]=int(persistence(post)>=8)
            r[tag+"_lastsit"]=int(seq[-1]==2)
        r["more_sit"]=int(r["hold_persistence"]>r["cut_persistence"])
        r["less_sit"]=int(r["hold_persistence"]<r["cut_persistence"])
        r["new_long"]=int(r["hold_sit8"] and not r["cut_sit8"])
        r["extra_sit_ms"]=r["hold_persistence"]-r["cut_persistence"]
    t.require(len(focus)==540,"Focus count")
    totals=[]
    for a in ARMS:
        groups=defaultdict(list)
        for r in focus:
            if r["model"]!=a:
                continue
            for k,v in (("all","all"),("event",r["event"]),("source",r["source"]),("seed",r["seed"]),
                        ("duration",r["frames"]),("case",r["source"]+str(r["frames"]))):
                groups[k,str(v)].append(r)
            if not r["pre_new"]:
                groups["sensitivity","not_standing"].append(r)
            if r["pre_old"]:
                groups["sensitivity","pre_sitting"].append(r)
        for (group,level),g in sorted(groups.items()):
            v=summarize(g)
            for k in ("hold_old_post8","cut_old_post8","base_ms","base_clean","base_recheck","extra_sit_ms",
                      *(tag+"_persistence" for tag in ("hold","cut","off","base"))):
                v[k]=mean(r[k] for r in g)
            for k in ("more_sit","less_sit","new_long",*(tag+s for tag in ("hold","cut","off","base")
                                                       for s in ("_sit8","_lastsit"))):
                v[k]=sum(r[k] for r in g)
            totals.append(dict(model=a,group=group,level=level,**v))
    t.write_rows(folder/"standing_summary.csv",totals)
    t.write_rows(folder/"standing_pairs.csv",focus)
    audit=[]
    for r in focus:
        key=tuple(r[k] for k in ("event","seed","model","source","frames"))
        for tag in ("hold","cut","off"):
            item=data[(*key,tag)]
            seq=item["predictions"][1:]
            prior=seq[:item["confirm_tick"]] if item["confirmed"] else seq
            audit.append(dict(event=r["event"],seed=r["seed"],model=r["model"],policy=tag,
                         source=r["source"],frames=r["frames"],returned=seq[r["frames"]//2],
                         final=seq[-1],reverted=int(item["confirmed"] and seq[-1]=="2"),
                         walk_errors=prior.count("0"),sit_errors=prior.count("2"),
                         sitting_ms=r[tag+"_persistence"]))
    t.write_rows(folder/"standing_errors.csv",audit)
    draw(folder,totals)
    t.write_json(folder/"report_receipt.json",dict(status="PASS",proof=t.checksum(folder/"verification.json"),
      script=t.checksum(Path(__file__)),files={n:t.checksum(folder/n) for n in
      ("standing_summary.csv","standing_pairs.csv","standing_errors.csv","stand_up.png","stand_up.pdf")}))


def draw(folder,totals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,3,figsize=(12,4.9))
    fig.subplots_adjust(left=.06,right=.98,top=.71,bottom=.24,wspace=.26)
    fig.text(.04,.91,"Does carrying the previous pose delay Standing?",fontsize=17,weight="bold",color="#14354a")
    fig.text(.04,.82,"6 transitions from 4 people   /   5 training seeds   /   6 outage conditions per transition",fontsize=11)
    g={r["model"]:r for r in totals if r["group"]=="all"}
    for ax,(field,title) in zip(axes,[("grid_ms","Standing confirmation (ms)"),
                                      ("recheck_ms","After visibility returns (ms)"),
                                      ("persistence","Initial Sitting run after return (ms)")]):
        for offset,policy,color in [(-.18,"hold","#08776e"),(.18,"cut","#ba500e")]:
            vals=[g[a][policy+"_"+field] for a in ARMS]
            bars=ax.bar(np.arange(3)+offset,vals,width=.34,label=policy,color=color)
            ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=9)
        ax.set_xticks(range(3),ARMS)
        ax.set_title(title,loc="left",fontsize=11)
        ax.set_ylim(0,max(1,ax.get_ylim()[1])*1.17)
        ax.spines[["top","right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc="upper right",frameon=False)
    fig.text(.04,.10,"Hold carries missing joints with decay. Cut blocks carryover across the injected gap. Lower is faster.",fontsize=10)
    fig.text(.04,.05,"Standing requires three consecutive predictions. Timeouts count as 1,280 ms from onset or 960 ms after return.",fontsize=10)
    for ext in ("png","pdf"):
        fig.savefig(folder/("stand_up."+ext),dpi=150)


if __name__=="__main__":
    analyze(Path(sys.argv[1]))
