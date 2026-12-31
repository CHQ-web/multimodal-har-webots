"""W4 paired decision experiment, preserving the previous action and tracking streams."""
import numpy as np
import torch
from run_semantic_y import REF,FOLDERS,t
from run_cross_rise import LONG,SHORT
from cross_rise_eval import decision,metrics,resample,labels,rows,write_rows,weights,predictor,cohort
from cross_rise_eval import REFERENCE,WLOCK,V,training,T,safer_videos
from semantic_r_speed import inputs as transitions
from semantic_x_stream import REF as P4,LOCK as PLOCK,ROOT as TRACK,route,candidates,inputs
from semantic_y_policy import ARMS,motion,replay
from semantic_y_report import report


def evaluate(raw,x,m,tid,seg,info,cues,at):
    p,flags=replay(raw,x,m,tid,seg)
    for r in flags:
        cues.append(dict(**info,relative=r["tick"]-at if at is not None else None,**r))
    return p


def event(data,p,at,info,seeds,action,target,h):
    if at+h>p.shape[-1]:
        return
    for i,arm in enumerate(ARMS):
        for l,seed in enumerate(seeds):
            q=p[i,l]
            y=q[at:at+h]
            b=p[0,l,at:at+h]
            r=metrics(y,b,target)
            r.update(lost=int(((b==target)&(y!=target)).sum()),gain=int(((b!=target)&(y==target)).sum()))
            data.append(dict(**info,action=action,seed=seed,arm=arm,h=h,
                    pre=int(q[at-1]==target),early3=int((q[at-3:at]==target).all()),
                    **r,trace=" ".join(map(str,y))))


def control(data,p,y,info,seeds):
    for c in (0,1,2):
        ok=y==c
        if not ok.any():
            continue
        for i,arm in enumerate(ARMS):
            for l,seed in enumerate(seeds):
                q=p[i,l]
                b=p[0,l]
                data.append(dict(**info,arm=arm,seed=seed,target=c,n=int(ok.sum()),
                    covered=int((q[ok]>=0).sum()),correct=int((q[ok]==c).sum()),
                    lost=int(((b==c)&ok&(q!=c)).sum()),gain=int(((b!=c)&ok&(q==c)).sum())))


def safer(data,controls,cues,seeds,subjects):
    proof,ids,events,x,m,skip=transitions()
    t.require(proof["seeds"]==seeds and not subjects.intersection(e["subject"] for e in events),"Overlap")
    by={(r["case"],int(r["event"]),int(r["seed"])):r for r in rows(SHORT/"transition_details.csv")
        if r["arm"]=="X0"}
    for i,e in enumerate(events):
        who=e["subject"].split("/")[-1]
        for case in ("clean","pose"):
            raw=np.full((len(seeds),69),-1,np.int8)
            for j,seed in enumerate(seeds):
                rec=by[case,e["event"],seed]
                raw[j,31+skip[i]:]=np.fromstring(rec["pre"]+" "+rec["trace"],sep=" ",dtype=int)
            xx=x[i].copy()
            if case=="pose":
                xx[33:41]=0
            info=dict(source="SAFER",person=who,clip=e["event"],case=case)
            # Accepted short clips have a single trajectory. Never pad history with votes.
            tid=np.where(m[i,:,4]>.5,0,-1)
            p=evaluate(raw,xx,m[i],tid,tid,info,cues,37)
            event(data,p,37,info,seeds,e["action"],e["new"],32)
    ref=t.read(t.checked(P4/"verification.json",PLOCK))
    r=t.read(t.checked(TRACK/"verification.json",ref["reference"]))
    names=safer_videos()
    for j,(s,d) in enumerate(inputs()):
        state=route(d,candidates(TRACK,r,j,d),"P4")
        with np.load(t.checked(P4/f"video{j+1}.npz",ref["files"][f"video{j+1}.npz"])) as f:
            np.testing.assert_array_equal(f["track"][-1],state["segment"])
            np.testing.assert_array_equal(f["tid"][-1],state["tid"])
        with np.load(LONG/f"video{j+1}.npz") as f:
            raw=f["pred"][0]
            np.testing.assert_array_equal(d["y"],f["y"])
            np.testing.assert_array_equal(seeds,f["seeds"])
        info=dict(source="SAFER-stream",person=names[j]["subject"],clip=j+1,case="clean")
        p=evaluate(raw,state["x"],motion(state["box"],state["tid"]),state["tid"],
                   state["segment"],info,cues,None)
        control(controls,p,d["y"],info,seeds)


def external(data,controls,cues,seeds,args):
    for task,folder in zip(("xrf","msr"),FOLDERS):
        for i,row in enumerate(t.read(folder/"progress.json")):
            who,anchor,walk=labels(task,i,row["clip"])
            fps=int(row["fps"])
            with np.load(folder/f"take_{i:02}.npz") as f:
                track,idx=resample(f,row["frames"],fps)
            a=int(np.searchsorted(idx,anchor if anchor is not None else walk[0]))
            m=motion(track["box"],track["tid"])
            for case,n in (("clean",0),("pose",8),("short",4),("long",12)):
                r=dict(track,x=track["x"].copy())
                r["x"][a-n//2:a+n//2]=0
                raw=decision(r,idx,fps,*args)[0][0]
                info=dict(source=task,person=who,clip=i,case=case)
                p=evaluate(raw,r["x"],m,r["tid"],r["segment"],info,cues,a)
                if anchor is not None:
                    for h in (20,32):
                        event(data,p,a,info,seeds,"Sitting->Standing",1,h)
                if walk:
                    mask=(idx>=walk[0])&(idx<walk[1])
                    control(controls,p,np.where(mask,0,-1),info,seeds)
                    if i==3:
                        event(data,p,a,info,seeds,"Sitting->Walking",0,20)


def validate(data,controls):
    def key(r):
        return tuple(str(r[k]) for k in ("source","clip","case","seed","h"))
    ref={key(r):r for r in rows(REF/"events.csv") if r["arm"]=="W4" and r["shift"]=="0"}
    for r in data:
        if r["arm"]=="Y0" and r["case"] in ("clean","pose"):
            old=ref.pop(key(r))
            for k in ("trace","ms","fixed_walk","fixed_relapse","confirmed","covered","person"):
                t.require(str(r[k])==old[k],"Y0 mismatch "+k)
    t.require(not ref,"Missing W4 events")
    base={(r["source"],r["clip"],r["target"],r["seed"]):r for r in rows(REF/"controls.csv")
          if r["arm"]=="W4"}
    for r in controls:
        if r["arm"]=="Y0" and r["case"]=="clean":
            old=base.pop((r["source"].split("-")[0],str(r["clip"]),str(r["target"]),str(r["seed"])))
            for k in ("correct","n","covered","person"):
                t.require(str(r[k])==old[k],"Control drift")
    t.require(not base,"Missing controls")


def study(out,ref):
    seeds=ref["seeds"]
    w=t.read(t.checked(REFERENCE/"verification.json",WLOCK))
    old=t.read(t.checked(V/"verification.json",w["reference"]))
    heads=t.read(t.checked(V/"release.json",old["files"]["release.json"]))
    orig,subjects,info=training()
    t.require(all(heads[k]==v for k,v in orig.items()) and info==w["training"],"Frozen heads")
    t.checked(T/"events.json",ref["catalog"])
    data,controls,cues=[],[],[]
    safer(data,controls,cues,seeds,subjects)
    _,_,a,model,baseline,_=cohort()
    models,*aux=weights()
    t.require(seeds==a["seeds"]==[m["training_seed"] for m in models],"Seed drift")
    torch.set_float32_matmul_precision("high")
    args=([predictor(m) for m in models],aux,model,baseline,heads)
    external(data,controls,cues,seeds,args)
    validate(data,controls)
    for name,items in (("events",data),("controls",controls),("recoveries",cues)):
        write_rows(out/(name+".csv"),items)
    report(out,data,controls,cues)
    return dict(arms=ARMS,observations=len(data),returns=len(cues),
                matched=sum(r["arm"]=="Y0" and r["case"] in ("clean","pose") for r in data))
