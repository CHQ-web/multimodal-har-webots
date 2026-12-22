"""Paired event metrics. Never feed labels into the policy."""
import numpy as np
from transition_metrics import confirm
from train_f_debias import write_rows


def report(out,results,events,arms,seeds,onset,skip):
    rows=[]
    for key,arr in results.items():
        _,source,n=key.split("_")
        j=int(n)//2
        for a,arm in enumerate(arms):
            for s,seed in enumerate(seeds):
                for e,p,k in zip(events,arr[a,s],skip,strict=True):
                    target=e["new"]
                    q=p[6:]
                    first=confirm(q,target,32)
                    wrong=np.flatnonzero(q!=target)
                    final=min(32,int(wrong[-1])+3 if len(wrong) else 2)
                    rows.append(dict(arm=arm,seed=seed,source=source,n=int(n),event=e["event"],kind=e["kind"],
                        action=e["action"],history=6-k,delay=40*first,recovery=40*confirm(q[j:],target,24),
                        confirmed=int(first<32),pre=int(p[5]==1),pre_any=int(1 in p[k:6]),
                        relapse=int(0 in q[first+1:]),stable=40*final,sustained=int(final<32),
                        walk=int(q[j]==0),walk8=np.mean(q[j:j+8]==0),stand8=np.mean(q[j:j+8]==1),
                        correct=np.mean(q==target),end=int(q[-1]==target),trace="".join(map(str,p[k:]))))
    write_rows(out/"traces.csv",rows)
    summary=[]
    for a,arm in enumerate(arms):
        for seed in [*seeds,"all"]:
            selected=[r for r in rows if r["arm"]==arm and seed in ("all",r["seed"])]
            for source in ("clean","pose","both","gap"):
                for action in sorted(set(r["action"] for r in selected)):
                    group=[r for r in selected if r["action"]==action and
                           (source==r["source"] or (source=="gap" and r["n"]))]
                    summary.append(dict(arm=arm,seed=seed,source=source,action=action,count=len(group),
                        **{k:float(np.mean([r[k] for r in group])) for k in ("delay","recovery","confirmed",
                           "pre","pre_any","relapse","stable","sustained","walk","walk8","stand8","correct","end")}))
    write_rows(out/"summary.csv",summary)
    write_rows(out/"onset.csv",[dict(arm=arm,walk=np.mean(v==0),stand=np.mean(v==1),sit=np.mean(v==2))
                                  for arm,v in zip(arms,onset,strict=True)])
