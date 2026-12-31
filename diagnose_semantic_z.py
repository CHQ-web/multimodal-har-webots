"""Post-hoc matched error audit. Never use this outcome-selected subset for tuning."""
from datetime import datetime
from pathlib import Path
import csv
import sys
import numpy as np
from run_semantic_z import t,ROOT,YLOCK,FOLDERS,REF,LOCK,checked,check
from semantic_z_eval import resample,labels,windows,filter_motion,pose_bank,visual_features,score
from semantic_z_eval import cohort,REFERENCE,WLOCK,V,rows,write_rows,ARMS
from semantic_w_eval import infer,prepare,policy
from semantic_t_policy import choose


def gait_clock(x,frame,ns,take):
    ids=np.flatnonzero(take)
    ids=ids[np.unique(frame[ids],return_index=True)[1]]
    valid=ids[(x[ids][:,[11,12,15,16],3]>.5).all(1)]
    times=ns[valid]/1e6
    return (len(valid),round(float(np.ptp(times)),3) if len(valid) else 0,
            round(float(np.diff(times).max()),3) if len(valid)>1 else 0)


def target_windows(keys):
    # Reconstruct exactly the prior step, the affected step and clean matched step.
    x,m,frames,ns,boxes=[],[],[],[],[]
    for task,folder in zip(("xrf","msr"),FOLDERS):
        for i,row in enumerate(t.read(folder/"progress.json")):
            ticks=sorted({k[2] for k in keys if k[:2]==(task,i)})
            if not ticks:
                continue
            with np.load(folder/f"take_{i:02}.npz") as f:
                r,idx=resample(f,row["frames"],int(row["fps"]))
            a=np.searchsorted(idx,labels(task,i,row["clip"])[1])
            for tick in ticks:
                for case in ("prior","pose","clean"):
                    k=a+(3 if case=="prior" else tick)
                    track=dict(r,x=r["x"].copy())
                    if case!="clean":
                        track["x"][a-4:a+4]=0
                    ends,xx,b=windows(track)
                    pos=np.flatnonzero(ends==k).item()
                    ix=np.arange(k-31,k+1)
                    x.append(xx[pos])
                    m.append(b[pos])
                    frames.append(idx[ix])
                    ns.append(np.rint(idx[ix]*(1e9/row["fps"])).astype(np.int64))
                    boxes.append(track["box"][ix])
    return tuple(map(np.asarray,(x,m,frames,ns,boxes)))


def audit(src,out):
    check()
    receipt=checked(src,t.checksum(src/"verification.json"))
    t.require(receipt["reference"]==YLOCK,"Reference drift")
    ref=checked(REF,LOCK)
    for task,folder in zip(("xrf","msr"),FOLDERS):
        checked(folder,ref["cache"][task])
    def ident(r):
        return r["source"],int(r["clip"]),int(r["seed"])
    anchor={ident(r):int(r["ms"])//40 for r in rows(src/"events.csv") if r["source"]!="SAFER"
            and r["case"]=="pose" and r["h"]=="32" and r["arm"]=="Z0" and r["action"]=="Sitting->Standing"}
    cache={}
    with (src/"stages.csv").open(encoding="utf-8-sig") as fp:
        for r in csv.DictReader(fp):
            if ident(r) in anchor and r["case"] in ("pose","clean") and int(r["tick"]) in (3,4,5):
                cache[ident(r),int(r["tick"]),r["arm"],r["case"]]=r
    selected=[(s,i,k,l) for (s,i,l),c in anchor.items() for k in (4,5)
              if k>c and cache[(s,i,l),k,"Z0","pose"]["final"]=="0"]
    order=sorted({key[:3] for key in selected},key=lambda u:(u[0]=="msr",u[1],u[2]))
    x,m,frame,ns,boxes=target_windows(order)
    w=t.read(t.checked(REFERENCE/"verification.json",WLOCK))
    v=t.read(t.checked(V/"verification.json",w["reference"]))
    heads=t.read(t.checked(V/"release.json",v["files"]["release.json"]))
    _,_,_,model,base,_=cohort()
    mm,_=filter_motion("W4",x,m)
    ok=m[:,:,4]>.5
    bank=pose_bank(x,frame,ns,ok)
    clocks=[gait_clock(*args) for args in zip(x,frame,ns,ok)]
    np.testing.assert_array_equal([n>=8 and span>=600 and gap<=240 for n,span,gap in clocks],
                                  np.isfinite(bank["swing"]).all(1))
    post=bank["q"]*score(bank["geo"],model["heads"]["pose"]).clip(-3,3)
    d=dict(frame=frame,rgb_ns=ns,boxes=boxes)
    feat,g,_=map(np.asarray,zip(*(visual_features(d,i,u) for i,u in enumerate(ok))))
    cam=g*score(feat,model["heads"]["visual"]).clip(-3,3)
    stage=prepare(x,mm,heads)
    output=[]
    for seed in receipt["seeds"]:
        for arm in ARMS:
            records=[cache[(s,i,seed),3 if c=="prior" else k,arm,"clean" if c=="clean" else "pose"]
                     for s,i,k in order for c in ("prior","pose","clean")]
            n5=np.array([[int(r["n5"]) for r in records]])
            diag={}
            t4=infer("T4",bank,n5,post,cam,np.zeros(len(x)),model["coef"],base,diag)
            v5=policy("V5",t4,n5,diag["sit"],stage,heads)
            np.testing.assert_array_equal(v5[0],[int(r["final"]) for r in records])
            # Isolate one term in T4. Use only the pre-return evidence, never clean labels.
            def transfer(swing,gate):
                alt=choose("T4",n5,post,cam,np.zeros(len(x)),model["coef"],swing,
                           diag["sit"],gate,diag["radar"])
                return policy("V5",alt,n5,diag["sit"],stage,heads)
            swing,gate=diag["swing"].copy(),diag["gate"].copy()
            swing[1::3],gate[1::3]=swing[::3],gate[::3]
            previous=transfer(swing,gate)
            off=transfer(np.zeros_like(swing),np.zeros_like(gate))
            for j,(s,i,k) in enumerate(order):
                if (s,i,k,seed) not in selected:
                    continue
                for u,c in enumerate(("prior","pose","clean")):
                    l=3*j+u
                    r=records[l]
                    output.append(dict(source=s,clip=i,seed=seed,arm=arm,tick=k,comparison=c,
                        raw=r["raw"],m4=r["m4"],n5=n5[0,l],t4=t4[0,l],v5=v5[0,l],final=r["final"],
                        walk=r["walk"],margin=r["margin"],selected=r["z5_selected"],
                        posture=post[l],camera=cam[l],sit_score=diag["sit"][0,l],
                        swing=diag["swing"][l],gate=diag["gate"][l],
                        samples=clocks[l][0],span_ms=clocks[l][1],gap_ms=clocks[l][2],
                        without_gait=off[0,l],prior_gait=previous[0,l]))
    write_rows(out/"paired.csv",output)
    t.write_json(out/"verification.json",dict(status="PASS",engine=t.REV,test_used=False,
       source=t.checksum(src/"verification.json"),script=t.checksum(Path(__file__)),
       errors=len(selected),positions=len(order),files={"paired.csv":t.checksum(out/"paired.csv")}))


if __name__=="__main__":
    src=Path(sys.argv[1]).resolve()
    t.require(src.parent==ROOT.resolve(),"Unexpected source")
    if len(sys.argv)==2:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=ROOT/datetime.now().strftime("diagnosis_%Y%m%d_%H%M%S_%f")
        out.mkdir()
        print(out,flush=True)
        execute([sys.executable,"-B",str(Path(__file__).resolve()),str(src),str(out)],t.HERE,timeout=600)
        t.require(t.read(out/"verification.json")["status"]=="PASS","Diagnosis failed")
        print("PASS")
    else:
        out=Path(sys.argv[2]).resolve()
        t.require(out.parent==ROOT.resolve() and not any(out.iterdir()),"Fresh output")
        audit(src,out)
