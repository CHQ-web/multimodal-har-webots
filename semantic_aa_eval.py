"""AA0–AA5 paired T4 ablation on the same tracked development inputs as Z0."""
import numpy as np
import torch
from run_semantic_aa import t,FOLDERS
from run_cross_rise import SHORT,LONG
from cross_rise_eval import metrics,resample,labels,rows,write_rows,weights,cohort,predictor
from cross_rise_eval import REFERENCE,WLOCK,V,training,T,safer_videos
from semantic_r_speed import inputs as transitions,windows as short_windows
from semantic_x_stream import REF as P4,LOCK as PLOCK,ROOT as TRACK,route,candidates,inputs,windows
from semantic_x_stream import predict,phase_features,score,run,pose_bank,filter_motion,visual_features
from semantic_t_eval import MOTION
from semantic_t_policy import infer,choose
from semantic_v_policy import prepare,policy
from semantic_aa_policy import ARMS,recover
from semantic_aa_report import report


def forward(x,m,slices,groups,safe,frames,ns,boxes,visual_clock,args):
    nets,aux,model,baseline,heads=args
    mm,_=filter_motion("W4",x,m)
    u,v=torch.from_numpy(x).cuda(),torch.from_numpy(mm).cuda()
    v[...,2:4]=0
    logits=np.stack([net(u,v) for net in nets])
    raw,sig=predict(x,mm,logits,*aux[:2])
    phase=score(phase_features(x,mm),aux[2])
    n5=raw[2].astype(np.int8)
    for ix in slices:
        for j in range(len(n5)):
            n5[j,ix]=run(raw[1,j,ix],raw[2,j,ix],sig[:,ix].T,phase[ix],"N5")
    ok=m[...,4]>.5
    bank=pose_bank(x,frames,ns,ok)
    visual=bank
    if visual_clock:
        idx=np.broadcast_to(np.arange(32),ok.shape)
        stamp=idx*40000000
        visual=pose_bank(x,idx,stamp,ok)
    else:
        idx,stamp=frames,ns
    post=visual["q"]*score(visual["geo"],model["heads"]["pose"]).clip(-3,3)
    d=dict(frame=idx,rgb_ns=stamp,boxes=boxes)
    feat,g,_=map(np.asarray,zip(*(visual_features(d,i,u) for i,u in enumerate(ok))))
    cam=g*score(feat,model["heads"]["visual"]).clip(-3,3)
    zero=np.zeros(len(x))
    diag={}
    original=infer("T4",bank,n5,post,cam,zero,model["coef"],baseline,diag)
    terms,age,veto,gaps,valid=recover(x,m,frames,ns,bank,diag,baseline["gait"],groups,safe)
    stage=prepare(x,mm,heads)
    result=[]
    for a,term in enumerate(terms):
        # Replace just the product of gait score and gate. Preserve all other T4 inputs.
        choice=choose("T4",n5,post,cam,zero,model["coef"],term,diag["sit"],np.ones_like(term),diag["radar"])
        if a==0:
            np.testing.assert_array_equal(choice,original)
        result.append(policy("V5",choice,n5,diag["sit"],stage,heads))
    return np.asarray(result,dtype=np.int8),dict(term=terms,age=age,veto=veto,gap=gaps,valid=valid)


def controls(data,p,y,info,seeds):
    for target in (0,1,2):
        ok=y==target
        if not ok.any():
            continue
        for i,a in enumerate(ARMS):
            for j,seed in enumerate(seeds):
                q,b=p[i,j],p[0,j]
                data.append(dict(**info,arm=a,seed=seed,target=target,n=int(ok.sum()),
                    covered=int((q[ok]>=0).sum()),correct=int((q[ok]==target).sum()),
                    lost=int(((b==target)&ok&(q!=target)).sum()),gain=int(((b!=target)&ok&(q==target)).sum())))


def record(data,steps,p,d,ends,at,info,seeds,action,target,horizons):
    for h in horizons:
        if at+h>p.shape[-1]:
            continue
        for i,a in enumerate(ARMS):
            for j,seed in enumerate(seeds):
                q=p[i,j]
                y=q[at:at+h]
                b=p[0,j,at:at+h]
                r=metrics(y,b,target)
                r.update(lost=int(((b==target)&(y!=target)).sum()),gain=int(((b!=target)&(y==target)).sum()))
                data.append(dict(**info,action=action,seed=seed,arm=a,h=h,
                     pre=int(q[at-1]==target),early3=int((q[at-3:at]==target).all()),
                     **r,trace=" ".join(map(str,y))))
    for ix in np.flatnonzero((ends>=at-1)&(ends<at+max(horizons))):
        k=int(ends[ix])
        steps.append(dict(**info,action=action,tick=k-at,valid=int(d["valid"][ix]),
            gap_ms=round(d["gap"][ix]/1e6,3),age=int(d["age"][ix]),veto=int(d["veto"][ix]),
            **{a:float(d["term"][i,ix]) for i,a in enumerate(ARMS)}))


def safer(data,steps,seeds,subjects,args):
    proof,ids,events,x,m,skip=transitions()
    t.require(proof["seeds"]==seeds and not subjects.intersection(e["subject"] for e in events),"Overlap")
    with np.load(MOTION/"safer.npz") as f:
        np.testing.assert_array_equal(f["ids"],ids)
        pts=f["pts"]
    idx=np.arange(38)[:,None]+np.arange(32)
    stamps=pts[:,idx].reshape(-1,32)
    originals={(r["case"],int(r["event"]),int(r["seed"])):r for r in rows(SHORT/"transition_details.csv")
               if r["arm"]=="X0"}
    for case in ("clean","pose"):
        xx=x.copy()
        if case=="pose":
            xx[:,33:41]=0
        z,b=short_windows(xx,m,"clean",0)
        chunks=[slice(j*38+off,(j+1)*38) for j,off in enumerate(skip)]
        groups=[np.arange(sl.start,sl.stop) for sl in chunks]
        safe=(b[...,4]>.5).all(1)
        c=np.cumsum(b[...,:2]*[1280,720],axis=1)
        half=b[...,2:4]*[640,360]
        boxes=np.concatenate([c-half,c+half],2)
        final,d=forward(z,b,chunks,groups,safe,stamps,np.rint(stamps*1e6).astype(np.int64),boxes,True,args)
        for i,e in enumerate(events):
            sl=chunks[i]
            ends=np.arange(skip[i],38)
            r={k:v[...,sl] for k,v in d.items()}
            p=np.full((len(ARMS),len(seeds),38),-1,np.int8)
            p[:,:,ends]=final[:,:,sl]
            for l,seed in enumerate(seeds):
                old=originals[case,e["event"],seed]
                trace=np.fromstring(old["pre"]+" "+old["trace"],sep=" ",dtype=int)
                np.testing.assert_array_equal(p[0,l,ends],trace)
            info=dict(source="SAFER",person=e["subject"].split("/")[-1],clip=e["event"],case=case)
            record(data,steps,p,r,ends,6,info,seeds,e["action"],e["new"],[32])


def video(r,source,pts,args):
    ends,x,m=windows(r)
    cut=np.diff(r["segment"][ends])!=0
    chunks=np.split(np.arange(len(ends)),np.flatnonzero(cut)+1)
    ii=ends[:,None]+np.arange(-31,1)
    same=(r["tid"][ii]==r["tid"][ends,None]).all(1)
    split=cut|(np.diff(ends)!=1)|(np.diff(r["tid"][ends])!=0)|(~same[:-1])|(~same[1:])
    groups=np.split(np.arange(len(ends)),np.flatnonzero(split)+1)
    final,d=forward(x,m,chunks,groups,same,source[ii],pts[ii],r["box"][ii],False,args)
    p=np.full((len(ARMS),len(args[0]),len(source)),-1,np.int8)
    p[:,:,ends]=final
    return p,d,ends


def external(data,steps,control,seeds,args):
    for task,folder in zip(("xrf","msr"),FOLDERS):
        print(task,flush=True)
        for i,row in enumerate(t.read(folder/"progress.json")):
            who,anchor,walk=labels(task,i,row["clip"])
            fps=int(row["fps"])
            with np.load(folder/f"take_{i:02}.npz") as f:
                track,idx=resample(f,row["frames"],fps)
            a=int(np.searchsorted(idx,anchor if anchor is not None else walk[0]))
            for case,n in (("clean",0),("pose",8),("short",4),("long",12)):
                r=dict(track,x=track["x"].copy())
                r["x"][a-n//2:a+n//2]=0
                p,d,ends=video(r,idx,np.rint(idx*(1e9/fps)).astype(np.int64),args)
                info=dict(source=task,person=who,clip=i,case=case)
                if anchor is not None:
                    record(data,steps,p,d,ends,a,info,seeds,"Sitting->Standing",1,[20,32])
                if walk:
                    controls(control,p,np.where((idx>=walk[0])&(idx<walk[1]),0,-1),info,seeds)
                    if i==3:
                        record(data,steps,p,d,ends,a,info,seeds,"Sitting->Walking",0,[20])


def streams(control,seeds,args):
    ref=t.read(t.checked(P4/"verification.json",PLOCK))
    r=t.read(t.checked(TRACK/"verification.json",ref["reference"]))
    for j,(s,d) in enumerate(inputs()):
        print("SAFER stream",j+1,flush=True)
        state=route(d,candidates(TRACK,r,j,d),"P4")
        with np.load(t.checked(P4/f"video{j+1}.npz",ref["files"][f"video{j+1}.npz"])) as f:
            np.testing.assert_array_equal(f["track"][-1],state["segment"])
            np.testing.assert_array_equal(f["tid"][-1],state["tid"])
        with np.load(LONG/f"video{j+1}.npz") as f:
            old=f["pred"][0]
            np.testing.assert_array_equal(d["y"],f["y"])
            np.testing.assert_array_equal(seeds,f["seeds"])
        p,_,_=video(state,np.arange(len(d["pts"])),np.rint(d["pts"]*1e6).astype(np.int64),args)
        np.testing.assert_array_equal(p[0],old)
        info=dict(source="SAFER-stream",person=s["subject"],clip=j+1,case="clean")
        controls(control,p,d["y"],info,seeds)


def validate(items,prior,key,fields):
    def index(r):
        return tuple(str(r[k]) for k in key)
    old={index(r):r for r in rows(prior) if r["arm"]=="Z0"}
    count=len(old)
    for r in items:
        if r["arm"]=="AA0":
            prev=old.pop(index(r))
            for k in fields:
                t.require(str(r[k])==prev[k],"W4 mismatch "+k)
    t.require(not old,"Incomplete replay")
    return count


def study(out,ref,Z,diag):
    seeds=ref["seeds"]
    w=t.read(t.checked(REFERENCE/"verification.json",WLOCK))
    old=t.read(t.checked(V/"verification.json",w["reference"]))
    heads=t.read(t.checked(V/"release.json",old["files"]["release.json"]))
    orig,subjects,info=training()
    t.require(all(heads[k]==v for k,v in orig.items()) and info==w["training"],"Frozen heads")
    t.checked(T/"events.json",ref["catalog"])
    _,_,a,model,baseline,_=cohort()
    models,*aux=weights()
    t.require(seeds==a["seeds"]==[m["training_seed"] for m in models],"Seed drift")
    data,control,steps=[],[],[]
    torch.set_float32_matmul_precision("highest")
    safer(data,steps,seeds,subjects,([predictor(m) for m in models],aux,model,baseline,heads))
    torch.set_float32_matmul_precision("high")
    args=([predictor(m) for m in models],aux,model,baseline,heads)
    external(data,steps,control,seeds,args)
    key=["source","clip","case","seed"]
    matched=validate(data,Z/"events.csv",key+["h"],["person","trace","ms","early3","fixed_relapse","covered"])
    for name,items in (("events",data),("evidence",steps)):
        write_rows(out/(name+".csv"),items)
    streams(control,seeds,args)
    count=validate(control,Z/"controls.csv",key+["target"],["person","correct","n","covered"])
    write_rows(out/"controls.csv",control)
    report(out,data,control,steps,diag)
    return dict(arms=ARMS,observations=len(data),stage_rows=len(steps),matched=matched,checked_controls=count)
