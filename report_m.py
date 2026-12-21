"""Fit and evaluate fixed M1-M4 corrections on a verified M0 replay."""
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
from evaluate_m import inputs,cases,t,T,DATA
from m_features import ARMS,features,fit,classify
from transition_metrics import confirm
from report_f_debias import metrics,summary


def worker(out):
    root=out.parent
    proof=t.read(root/"cache.json")
    t.require(proof["script"]==t.checksum(t.HERE/"evaluate_m.py") and proof["engine"]==t.REV,"Cache version")
    cfg,data,x,m=inputs()
    seeds=proof["seeds"]
    d=data["train"]
    f=features(d["X"],d["motion"])
    heads={a:fit(f,d["y"],d["domain"],a) for a in ARMS}
    t.write_json(out/"heads.json",heads)
    y=data["validation"]["y"]
    events=t.read(t.checked(T/"events.json",t.read(T/"verification.json")["files"]["events.json"]))
    rows=[]
    scores={(a,s):{} for a in ["M0",*heads] for s in seeds}
    saved={}
    with np.load(t.checked(root/"scores.npz",proof["sha"])) as cache:
        for key,z,b in cases(data,x,m):
            f=features(z,b)
            logits=cache[key]
            predictions=dict(classify(logits,f,heads))
            saved[key]=np.stack(list(predictions.values())).astype(np.uint8)
            for arm,allp in predictions.items():
                t.require(np.array_equal(allp==2,predictions["M0"]==2),"Changed Sitting")
                for seed,p in zip(seeds,allp,strict=True):
                    if not key.startswith("event_"):
                        r=metrics(y,p)
                        r["walk_stand"]=float(np.mean(p[y==0]==1))
                        r["stand_walk"]=float(np.mean(p[y==1]==0))
                        scores[arm,seed][key]=r
                        continue
                    _,source,n=key.split("_")
                    j=int(n)//2
                    for e,seq in zip(events,p.reshape(-1,33),strict=True):
                        q=seq[1:]
                        target=e["new"]
                        delay=confirm(q,target,32)
                        recovery=confirm(q[j:],target,24)
                        rows.append(dict(arm=arm,seed=seed,event=e["event"],kind=e["kind"],action=e["action"],
                            source=source,n=int(n),ms=40*delay,recovery=40*recovery,confirmed=int(delay<32),
                            recovered=int(recovery<24),end=int(q[-1]==target),pre=int(seq[0]==target),
                            walking=int(q[j]==0),walking8=float(np.mean(q[j:j+8]==0)),
                            standing=int(q[j]==1),trace="".join(map(str,seq))))
    np.savez_compressed(out/"predictions.npz",**saved)
    t.write_rows(out/"events.csv",rows)
    val=[]
    for (arm,s),records in scores.items():
        r=summary(records,"macro_f1")
        val.append(dict(arm=arm,seed=s,**r,**{k:records["clean"][k] for k in ("walk_stand","stand_walk")}))
    t.write_rows(out/"validation.csv",val)
    t.write_json(out/"conditions.json",{f"{a}_{s}":v for (a,s),v in scores.items()})
    report=[]
    for arm in ["M0",*heads]:
        for seed in [*seeds,"all"]:
            match=lambda r:r["arm"]==arm and seed in ("all",r["seed"])
            v=[r for r in val if match(r)]
            line=dict(arm=arm,seed=seed)
            for k in v[0]:
                if k not in line:
                    line[k]=np.mean([r[k] for r in v])
            changes=[r for r in rows if match(r) and r["kind"]=="switch"]
            for name,action,gap in (("rise","Sitting->Standing",True),("normal","Sitting->Standing",False),
                                    ("start","Standing->Walking",True),("stop","Walking->Standing",True),
                                    ("all",None,True)):
                group=[r for r in changes if bool(r["n"])==gap and (not action or r["action"]==action)]
                line[name+"_n"]=len(group)
                for k in ("ms","recovery","confirmed","recovered","end","pre","walking","walking8","standing"):
                    line[name+"_"+k]=np.mean([r[k] for r in group])
            report.append(line)
    t.write_rows(out/"summary.csv",report)
    t.require(abs(report[5]["rise_ms"]-766.22222)<.001 and report[5]["rise_n"]==180,"Baseline mismatch")
    t.write_json(out/"verification.json",dict(status="PASS",engine=t.REV,test_used=False,
        cache=proof,manifest=t.checksum(DATA/"windows.json"),events=t.checksum(T/"events.json"),
        code={k:t.checksum(t.HERE/k) for k in ("m_features.py","report_m.py")},
        files={p.name:t.checksum(p) for p in out.iterdir()}))


if __name__=="__main__":
    if sys.argv[1]=="--worker":
        worker(Path(sys.argv[2]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=Path(sys.argv[1]).resolve()/datetime.now().strftime("analysis_%Y%m%d_%H%M%S")
        out.mkdir()
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker",str(out)],t.HERE,timeout=1800)
        t.require((out/"verification.json").exists(),"No receipt")
        print("PASS",out)
