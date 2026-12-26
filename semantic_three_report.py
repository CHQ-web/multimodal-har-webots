"""All denominators include abstentions except conditional accuracy."""
import numpy as np
from semantic_three_way import ARMS
from train_f_debias import write_json,write_rows


def measure(y,p,base):
    keep=p>=0
    cm=np.bincount(3*y[keep].astype(int)+p[keep],minlength=9).reshape(3,3)
    n=np.bincount(y.astype(int),minlength=3)
    def rate(i,j):
        return cm[i,j]/n[i] if n[i] else None
    m=dict(n=len(y),covered=int(keep.sum()),walk=int(n[0]),stand=int(n[1]),sit=int(n[2]),
           stand_sit=rate(1,2),sit_stand=rate(2,1),stand_walk=rate(1,0),walk_stand=rate(0,1),
           walk_sit=rate(0,2),sit_walk=rate(2,0),stand_recall=rate(1,1),walk_recall=rate(0,0),
           sit_recall=rate(2,2),swaps=int(cm[0,1]+cm[1,0]),
           swap_rate=(cm[0,1]+cm[1,0])/(n[0]+n[1]),
           macro_f1=float(np.mean(2*cm.diagonal()/(n+cm.sum(0)))) if min(n)>0 else None,
           correct_share=float(cm.trace()/len(y)),accuracy=float(cm.trace()/keep.sum()),
           restored=int(((y==1)&(base==2)&(p==1)).sum()),
           diverted=int(((y==1)&(base==2)&(p==0)).sum()))
    return m,cm


def report(out,d,seeds):
    floor=d["split"]=="floor_reviewed"
    groups=dict(Lobby=~floor,Floors=floor,F4=d["scene"]=="F4",F8=d["scene"]=="F8")
    for name,mask in list(groups.items())[:2]:
        groups[name+"_paired"]=mask&d["paired"]
        groups[name+"_L8"]=mask&d["present"]
        groups[name+"_missing"]=mask&~d["present"]
    rows=[]
    summary=[]
    matrices={}
    for name,mask in groups.items():
        if not mask.any():
            continue
        for arm,allp in zip((*ARMS,"M10_no_L8"),[*d["pred"],d["no10"]],strict=True):
            records=[]
            for j,seed in enumerate(seeds):
                r,cm=measure(d["y"][mask],allp[j,mask],d["pred"][0,j,mask])
                records.append(r)
                rows.append(dict(subset=name,arm=arm,seed=seed,**r))
                matrices[f"{name}_{arm}_{seed}"]=cm.tolist()
            summary.append(dict(subset=name,arm=arm,**{k:float(np.mean([x[k] for x in records]))
                             if r[k] is not None else None for k in r}))
    write_json(out/"confusion.json",matrices)
    write_rows(out/"per_seed.csv",rows)
    write_rows(out/"summary.csv",summary)
