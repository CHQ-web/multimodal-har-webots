"""Post-hoc restart diagnostics and coverage plot for a verified replay."""
import argparse
from collections import Counter
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from real_data import checksum, table
from safer_quality import read, require
from ost_lidar.model import GROUPS


def report(run):
    proof = read(run/"verification.json")
    require(proof["status"]=="PASS" and proof["passes"]==2,"Unverified replay")
    for folder in (run/"pass1",run/"pass2"):
        require(checksum(folder/"summary.json")==proof["summary"],"Changed summary")
        s = read(folder/"summary.json")
        for name,h in s["products"].items():
            require(checksum(folder/name)==h,"Product changed")
    history = {k:{} for k in GROUPS}
    counts = {k:Counter() for k in GROUPS}
    with (run/"pass1/decisions.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            f,tid,t = (int(row[h]) for h in ("frame","track_id","rgb_ns"))
            for k in GROUPS:
                if row[k]!="accept":
                    continue
                c = counts[k]
                c["accepted"]+=1
                d = float(row["range_m"])
                if tid in history[k]:
                    pf,pt,pd = history[k][tid]
                    if f==pf+1 and t-pt<=150000000:
                        c["adjacent"]+=1
                        c["jumps"]+=int(abs(d-pd)>.5)
                    if f>pf+1 and t-pt<=500000000:
                        c["restart"]+=1
                        c["large_restart"]+=int(abs(d-pd)>1.)
                history[k][tid]=(f,t,d)
    rows = []
    for k,c in counts.items():
        v = s["groups"][k]
        require(all(c[h]==v[h] for h in ("accepted","adjacent","jumps")),"Count mismatch")
        rows.append(dict(group=k,**v,restarts_500ms=c["restart"],restart_jump_1m=c["large_restart"],
                         restart_rate=c["large_restart"]/c["restart"] if c["restart"] else None))
        print(k,c["large_restart"],c["restart"])
    table(run/"overview.csv",rows,list(rows[0]))
    for src,metrics in s["reviews"].items():
        data = [dict(group=k,**v) for k,v in metrics.items()]
        table(run/(src+"_scores.csv"),data,list(data[0]))
    fig,axes = plt.subplots(1,3,figsize=(12.5,4.2))
    fig.subplots_adjust(left=.06,right=.98,bottom=.22,top=.74,wspace=.28)
    fig.text(.055,.9,"Semantic2D   /   Reliability of camera–LiDAR associations",weight="bold",size=16,color="#183449")
    fig.text(.055,.82,"Development sequence    •    33,165 track observations    •    13,522 frames",color="#4a5968")
    for ax,field,title in zip(axes,["coverage","jump_rate","restart_rate"],
                               ["Accepted boxes","Adjacent jumps > 0.5 m","Restart jumps > 1 m"]):
        vals = [100*r[field] if r[field] is not None else 0 for r in rows]
        bars = ax.barh(GROUPS,vals,color=["#496481","#148173","#496481","#496481","#496481"],height=.59)
        ax.invert_yaxis()
        ax.set_title(title,size=11,loc="left",pad=8,weight="bold")
        ax.set_xlim(0,max(vals)*1.36+.01)
        ax.bar_label(bars,labels=[f"{v:.2f}%" if r[field] is not None else "n/a" for v,r in zip(vals,rows)],padding=4,size=9)
        ax.tick_params(length=0)
        ax.set_xticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.055,.10,"Adjacent pairs require two accepted frames within 150 ms. Restarts skip at least one frame and return within 500 ms.",size=10)
    fig.text(.055,.04,"Each method retains different pairs. These rates describe continuity, not identity accuracy.",size=10,color="#526572")
    fig.savefig(run/"overview.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    report(p.parse_args().run)
