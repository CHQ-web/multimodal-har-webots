"""Paired comparisons. All windows retained in rate denominators."""
import numpy as np
from semantic_three_report import measure
from semantic_t_policy import ARMS as MAIN, CONTROL
ARMS=MAIN+(CONTROL,)
from train_safer_gcn_tcn import write_rows,write_json


def report(out,z,seeds,pred,b,audit):
    y=z["y"]
    baseline=pred[0]
    swing=np.where(np.isfinite(b["swing"]).all(1),audit["swing"],np.nan)
    radar=b["laser_score"]
    keep=(baseline>=0)
    swapped=(baseline!=y)&keep&(y<2)&(baseline<2)
    groups=dict(All=y>=0,Floors=z["scene"]!="Lobby",Lobby=z["scene"]=="Lobby",
                F4=z["scene"]=="F4",F8=z["scene"]=="F8",Gait=np.isfinite(swing),
                Radar=np.isfinite(radar),Both=np.isfinite(swing)&np.isfinite(radar))
    sm,per,details,cm=[],[],[],{}
    for arm,p in zip(ARMS,pred):
        np.testing.assert_array_equal(p>=0,keep)
        for name,ix in groups.items():
            metrics=[]
            for j,seed in enumerate(seeds):
                m,c=measure(y[ix],p[j,ix],baseline[j,ix])
                cm[f"{arm}_{name}_{seed}"]=c.tolist()
                v={k:m[k] for k in ("swaps","swap_rate","walk_stand","stand_walk","walk_recall",
                    "stand_recall","sit_recall","macro_f1","correct_share")}
                metrics.append(v)
                per.append(dict(subset=name,arm=arm,seed=seed,**v))
            now=(p!=y)&keep&(y<2)&(p<2)
            avg={k:np.mean([r[k] for r in metrics]) if metrics[0][k] is not None else ""
                 for k in metrics[0]}
            sm.append(dict(subset=name,arm=arm,n=ix.sum(),**avg,coverage=keep[:,ix].mean(),
                sit_fp=(ix&(y!=2)&(p==2)).sum(),sit_tp=(ix&(y==2)&(p==2)).sum(),
                upright_errors=(ix&(y<2)&(p!=y)).sum(),swaps_total=now[:,ix].sum(),fixed=(ix&swapped&(p==y)).sum(),
                to_sit=(ix&swapped&(p==2)).sum(),new_swaps=(ix&now&~swapped).sum(),
                sit_gain=(ix&(y==2)&(baseline!=2)&(p==2)).sum(),
                sit_lost=(ix&(y==2)&(baseline==2)&(p!=2)).sum(),
                all_gain=(ix&(baseline!=y)&(p==y)).sum(),all_lost=(ix&(baseline==y)&(p!=y)).sum(),
                changed_windows=(ix&(p!=baseline).any(0)).sum()))
    for i in range(len(y)):
        details.append(dict(window=z["window_id"][i],scene=z["scene"][i],track=z["track_id"][i],
            frame=z["frame"][i,0],label=y[i],gait=swing[i],radar=radar[i],
            gait_weight=audit['gate'][i],lidar_scale=2*audit['radar'][i],**{arm:" ".join(map(str,p[:,i])) for arm,p in zip(ARMS,pred)}))
    for name,rows in (("summary",sm),("per_seed",per),("by_window",details)):
        write_rows(out/(name+".csv"),rows)
    write_json(out/"confusion.json",cm)
    np.savez_compressed(out/"predictions.npz",arms=ARMS,seeds=seeds,y=y,window=z["window_id"],
        scene=z["scene"],track=z["track_id"],pred=pred,gait=swing,laser=radar,**audit)

    # Additional paired audits isolate gating from a change in the average cue weight.
    pairs=[]
    for ref,arm in ((0,2),(1,2),(2,3),(3,4),(6,4),(4,5),(2,5)):
        left,right=pred[ref],pred[arm]
        for name,ix in groups.items():
            before=(left!=y)&(left<2)&(left>=0)&(y<2)
            after=(right!=y)&(right<2)&(right>=0)&(y<2)
            pairs.append(dict(subset=name,reference=ARMS[ref],arm=ARMS[arm],
                changed=((left!=right)&ix).sum(),windows=((left!=right).any(0)&ix).sum(),
                corrected=(before&(right==y)&ix).sum(),diverted=(before&(right==2)&ix).sum(),
                new=(after&~before&ix).sum(),gain=((left!=y)&(right==y)&ix).sum(),
                lost=((left==y)&(right!=y)&ix).sum()))
    write_rows(out/"paired.csv",pairs)
    quality=[]
    for name,x,w in (("gait",swing,audit["gate"]),("L8",radar,audit["radar"])):
        for group,ix in groups.items():
            selected=ix&(y<2)&np.isfinite(x)&keep[0]
            if not selected.any():
                continue
            correct=(x[selected]>0)==y[selected]
            v=w[selected]
            quality.append(dict(cue=name,subset=group,n=len(v),correct=correct.sum(),
                mean=v.mean(),sd=v.std(),minimum=v.min(),maximum=v.max(),
                correct_weight=v[correct].mean() if correct.any() else "",
                wrong_weight=v[~correct].mean() if (~correct).any() else "",
                brier=np.mean((v-correct)**2)))
    write_rows(out/"reliability.csv",quality)
