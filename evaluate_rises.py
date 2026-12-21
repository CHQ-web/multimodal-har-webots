"""Compare the archived M4 and two causal train-only corrections."""
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
from extract_rises import train_plan
from transition_data_v2 import extract
from evaluate_m import t,inputs,cases,T,DATA
from rise_features import train,predict
from transition_metrics import confirm
from report_f_debias import metrics,summary

M=t.RESULTS/"m_transition/run_20261222_004107/analysis_20261222_004247"
ARMS=("M4","N1","N2")


def cohort(root,out,data,events):
    cfg=t.read(root/"plan.json")
    receipt=t.read(root/"receipt.json")
    t.require(cfg==train_plan() and receipt["plan"]==t.checksum(root/"plan.json") and
              not receipt["test_used"],"Wrong training plan")
    xs,ms,audit,labels=[],[],[],[]
    held=set(data["validation"]["subject"])|{e["subject"] for e in events}
    train_ids=set(data["train"]["subject"])
    for scene in cfg["scenes"]:
        subject="SAFER/"+scene["subject"]
        t.require(subject not in held and subject in train_ids,"Wrong subject")
        path=root/(scene["scene"]+".npz")
        with np.load(t.checked(path,receipt["files"][path.name]["sha"])) as f:
            d=dict(f)
        t.require(np.all(np.diff(d["pts"])>=0),"Timestamp reversal")
        for e in scene["events"]:
            pair,status=extract(d,e)
            audit.append(dict(subject=subject,scene=scene["scene"],**e,status=status,
                              row=len(xs) if pair else -1))
            if pair:
                x,m,_,_=pair
                xs.append(x)
                ms.append(m)
                labels.append(e["new"])
    t.write_rows(out/"selection.csv",audit)
    t.require(set(labels)=={0,1},"Both kinds of rise are required")
    arrays=np.stack(xs),np.stack(ms),np.array(labels)
    np.savez_compressed(out/"train_rises.npz",X=arrays[0],motion=arrays[1],target=arrays[2])
    return arrays


def report(out,events,seeds,allp,y):
    traces=[]
    robust=[]
    conditions={}
    for i,arm in enumerate(ARMS):
        for j,seed in enumerate(seeds):
            rec={}
            for key,p in allp.items():
                seq=p[i,j]
                if not key.startswith("event_"):
                    r=metrics(y,seq)
                    r.update(walk_stand=float(np.mean(seq[y==0]==1)),stand_walk=float(np.mean(seq[y==1]==0)))
                    rec[key]=r
                    continue
                _,source,n=key.split("_")
                k=int(n)//2
                for event,pred in zip(events,seq.reshape(-1,33),strict=True):
                    target=event["new"]
                    q=pred[1:]
                    delay=confirm(q,target,32)
                    recovery=confirm(q[k:],target,24)
                    traces.append(dict(arm=arm,seed=seed,source=source,n=int(n),event=event["event"],
                        action=event["action"],kind=event["kind"],delay=delay*40,recovery=recovery*40,
                        confirmed=int(delay<32),end=int(q[-1]==target),pre_stand=int(pred[0]==1),
                        walk=int(q[k]==0),stand=int(q[k]==1),walk8=float(np.mean(q[k:k+8]==0)),
                        stand8=float(np.mean(q[k:k+8]==1)),trace="".join(map(str,pred))))
            conditions[f"{arm}_{seed}"]=rec
            robust.append(dict(arm=arm,seed=seed,**summary(rec,"macro_f1"),
                         walk_stand=rec["clean"]["walk_stand"],stand_walk=rec["clean"]["stand_walk"]))
    t.write_rows(out/"traces.csv",traces)
    t.write_rows(out/"robustness.csv",robust)
    t.write_json(out/"conditions.json",conditions)
    rows=[]
    for arm in ARMS:
        for seed in [*seeds,"all"]:
            keep=[r for r in traces if r["arm"]==arm and seed in ("all",r["seed"]) and r["kind"]=="switch"]
            for action in sorted({r["action"] for r in keep}):
                for gap in (False,True):
                    group=[r for r in keep if r["action"]==action and bool(r["n"])==gap]
                    rows.append(dict(arm=arm,seed=seed,action=action,gap=int(gap),count=len(group),
                        **{key:float(np.mean([r[key] for r in group])) for key in (
                            "delay","recovery","confirmed","end","pre_stand","walk","stand","walk8","stand8")}))
    t.write_rows(out/"summary.csv",rows)


def early_check(folder,out,baseline,heads,seeds):
    receipt=t.read(folder/"onset.json")
    t.require(not receipt["test_used"],"Unexpected onset data")
    t.checked(folder/"receipt.json",receipt["receipt"])
    rows=[]
    with np.load(t.checked(folder/"early.npz",receipt["sha"])) as d:
        t.require(list(d["seeds"])==seeds,"Unpaired models")
        p,_=predict(d["X"],d["motion"],d["logits"],baseline,heads)
        for arm,preds in zip(ARMS,p,strict=True):
            for seed,flat in zip(seeds,preds,strict=True):
                for event,q in zip(d["events"],flat.reshape(-1,8),strict=True):
                    rows.append(dict(arm=arm,seed=seed,event=int(event),first_walk=int(q[0]==0),
                        walk8=np.mean(q==0),stand8=np.mean(q==1),sit8=np.mean(q==2),trace="".join(map(str,q))))
    t.write_rows(out/"onset.csv",rows)
    return receipt


def worker(root,early,out):
    proof=t.read(M/"verification.json")
    t.require(proof["status"]=="PASS" and not proof["test_used"] and proof["engine"]==t.REV,"Invalid M4")
    _,data,x,m=inputs()
    events=t.read(t.checked(T/"events.json",proof["events"]))
    t.checked(DATA/"windows.json",proof["manifest"])
    arrays=cohort(root,out,data,events)
    heads=train(data["train"],*arrays)
    t.write_json(out/"heads.json",heads)
    baseline=t.read(t.checked(M/"heads.json",proof["files"]["heads.json"]))["M4"]
    onset=early_check(early,out,baseline,heads,proof["cache"]["seeds"])
    allp,diagnostics={},{}
    count=0
    with np.load(t.checked(M.parent/"scores.npz",proof["cache"]["sha"])) as scores, np.load(
            t.checked(M/"predictions.npz",proof["files"]["predictions.npz"])) as ref:
        for key,z,b in cases(data,x,m):
            p,d=predict(z,b,scores[key],baseline,heads)
            t.require(np.array_equal(p[0],ref[key][4]) and np.all((p==2)==(p[0]==2))
                      and np.isfinite(d).all(),"M4 drift or invalid prediction "+key)
            count+=p[0].size
            allp[key]=p
            diagnostics[key]=d
    t.require(count==proof["cache"]["verified"],"Missing cases")
    np.savez_compressed(out/"predictions.npz",**allp)
    np.savez_compressed(out/"gate_scores.npz",**diagnostics)
    report(out,events,proof["cache"]["seeds"],allp,data["validation"]["y"])
    t.write_json(out/"verification.json",dict(status="PASS",test_used=False,engine=t.REV,
        verified_M4=count,arms=ARMS,onset=onset,training=t.checksum(root/"receipt.json"),baseline=t.checksum(M/"verification.json"),
        code={k:t.checksum(t.HERE/k) for k in ("extract_rises.py","evaluate_rises.py","rise_features.py",
            "extract_transition_v2.py","transition_data_v2.py","evaluate_m.py","m_features.py")},
        files={p.name:t.checksum(p) for p in out.iterdir()}))


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    early=Path(sys.argv[2]).resolve()
    if len(sys.argv)==4:
        worker(root,early,Path(sys.argv[3]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=root/datetime.now().strftime("comparison_%Y%m%d_%H%M%S")
        out.mkdir()
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(root),str(early),str(out)],t.HERE,timeout=3600)
        t.require((out/"verification.json").exists(),"No verification receipt")
        print("PASS",out)
