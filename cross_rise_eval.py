"""Paired replay of W4, X3, X5 and guarded X5. No validation fitting."""
import numpy as np
import torch
from run_cross_rise import t,SHORT,LONG,EXTRA,ROOT,LOCK
from cross_rise_sources import videos
from cross_rise_labels import labels
from continuous_safer import videos as safer_videos
from semantic_r_speed import T
from report_semantic_r import rows
from transition_metrics import confirm
from train_safer_gcn_tcn import write_rows
from semantic_x_eval import REFERENCE,V,LOCK as WLOCK,training,cohort,weights,predictor
from semantic_x_stream import windows,route,finish,filter_motion,predict,score,phase_features,run
from semantic_t_policy import pose_bank
from semantic_fusion_heads import visual_features
from semantic_x_policy import evidence,hold

ARMS=("W4","X3","X5","X5+")


def four(raw,risk,budget,guard):
    return np.stack([raw,hold("X3",raw,risk,budget),hold("X5",raw,risk,budget),
                     hold("X5",raw,guard,budget)])


def resample(f,n,fps):
    groups=[[] for _ in range(n)]
    for k,h,b,x in zip(f["index"],f["tid"],f["box"],f["x"],strict=True):
        groups[k].append((h,b,x))
    d=dict(tick=np.arange(n),count=list(map(len,groups)),tid=np.full(n,-1),
           box=np.zeros((n,4),np.float32),x=np.zeros((n,17,4),np.float32))
    for i,g in enumerate(groups):
        if len(g)==1:
            d["tid"][i],d["box"][i],d["x"][i]=g[0]
    native=route(d,groups,"P4")
    idx=np.arange((n*25+fps-1)//fps)*fps//25
    return {k:native[k][idx] for k in ("x","box","segment","tid")},idx


def decision(r,source,fps,nets,aux,model,baseline,heads):
    ends,x,m=windows(r)
    result=np.full((4,len(nets),len(source)),-1,np.int8)
    if not len(ends):
        return result,0,0
    mm,flags=filter_motion("W4",x,m)
    signal=evidence(x,mm,flags)
    # Keep N5 state over P4-bridged gaps, but never extend a standing hold across one.
    z,v=torch.from_numpy(x).cuda(),torch.from_numpy(mm).cuda()
    v[...,2:4]=0
    logits=np.stack([net(z,v) for net in nets])
    raw,sig=predict(x,mm,logits,*aux[:2])
    phase=score(phase_features(x,mm),aux[2])
    base=np.full((len(nets),len(ends)),-1,dtype=np.int8)
    cut=np.diff(r["segment"][ends])!=0
    for ix in np.split(np.arange(len(ends)),np.flatnonzero(cut)+1):
        for j in range(len(nets)):
            base[j,ix]=run(raw[1,j,ix],raw[2,j,ix],sig[:,ix].T,phase[ix],"N5")
    chunks=np.split(np.arange(len(ends)),np.flatnonzero(cut|(np.diff(ends)!=1)|
                     (np.diff(r["tid"][ends])!=0))+1)
    pred=np.full_like(base,-1)
    for start in range(0,len(ends),1024):
        sl=slice(start,start+1024)
        ticks=ends[sl,None]+np.arange(-31,1)
        idx=source[ticks]
        ns=np.rint(idx*(1e9/fps)).astype(np.int64)
        ok=m[sl,:,4]>.5
        bank=pose_bank(x[sl],idx,ns,ok)
        post=bank["q"]*score(bank["geo"],model["heads"]["pose"]).clip(-3,3)
        d=dict(frame=idx,rgb_ns=ns,boxes=r["box"][ticks])
        feat,g,_=map(np.asarray,zip(*(visual_features(d,i,u) for i,u in enumerate(ok))))
        cam=g*score(feat,model["heads"]["visual"]).clip(-3,3)
        pred[:,sl],_=finish("W4",x[sl],mm[sl],{},base[:,sl],post,cam,np.zeros(len(ok)),
                            model,baseline,bank,heads)
    for j in range(len(nets)):
        for ix in chunks:
            result[:,j][:,ends[ix]]=four(pred[j,ix],signal["risk"][ix],
                                         signal["budget"][ix],flags["guard"][ix])
    return result,int(signal["risk"].sum()),int(flags["guard"].sum())


def metrics(y,b,target):
    n=len(y)
    k=confirm(y,target,n)
    ref=confirm(b,target,n)
    post=y[k+1:]
    bp=b[ref+1:]
    after=y[ref+1:]
    # A missed confirmation, lost coverage or confirmation on the last tick
    # cannot count as a successful stable follow-up.
    eligible=len(post)>0 and (post>=0).all()
    matched=len(bp)>0 and (bp>=0).all()
    # A Walking vote is a relapse only when the expected state is Standing.
    assess=matched and target==1
    walk_ix=np.flatnonzero(after==0)
    first=int(ref+1+walk_ix[0]) if matched and len(walk_ix) and target==1 else -1
    sustained=matched and len(after)>=3 and confirm(after,0,len(after))<len(after)
    return dict(confirmed=int(k<n),ms=k*40,within=int(k*40<=300 and k<n),
        slower=int(k>ref),faster=int(k<ref),eligible=int(eligible),
        relapse=int(target==1 and eligible and (post==0).any()),any_back=int(eligible and (post!=target).any()),
        stable300=int(eligible and k*40<=300 and (post==target).all()),
        paired=int(assess),fixed_walk=int((after==0).sum()) if assess else 0,
        fixed_n=len(bp) if assess else 0,
        fixed_relapse=int(assess and (after==0).any()),
        first_walk_tick=first,sustained=int(sustained and target==1),
        rescued=int(assess and (bp==0).any() and (after==target).all()),
        covered=int((y>=0).sum()),correct=int((y==target).sum()),edited=int((y!=b).sum()))


def event(data,p,at,target,h,**meta):
    if at+h>p.shape[-1]:
        return
    t.require(np.all((p>=0)==(p[0]>=0)),"Coverage drift")
    for arm,q in zip(ARMS,p,strict=True):
        y=q[at:at+h]
        counts=metrics(y,p[0,at:at+h],target)
        data.append(dict(**meta,arm=arm,h=h,pre=int(at>0 and q[at-1]==target),
                         early3=int(at>=3 and np.all(q[at-3:at]==target)),
                         **counts,trace=" ".join(map(str,y))))


def control(data,p,y,**meta):
    for arm,q in zip(ARMS,p,strict=True):
        for c in (0,1,2):
            ok=y==c
            if not ok.any():
                continue
            data.append(dict(**meta,arm=arm,target=c,n=ok.sum(),covered=(q[ok]>=0).sum(),
                correct=(q[ok]==c).sum(),lost=((p[0]==c)&ok&(q!=c)).sum(),
                gain=((p[0]!=c)&ok&(q==c)).sum()))


def safer(events,controls,subjects,seeds):
    catalog=t.read(t.checked(T/"events.json",t.read(T/"verification.json")["files"]["events.json"]))
    t.require(not subjects.intersection(e["subject"] for e in catalog),"Training overlap")
    by={str(e["event"]):e for e in catalog if e["kind"]=="switch"}
    people=[s["subject"] for s in safer_videos()]
    t.require(len(by)==57 and len(people)==4 and by["15"]["subject"]=="SAFER/"+people[0],"Roster")
    w=t.read(t.checked(REFERENCE/"verification.json",WLOCK))
    keep={(r["case"],r["event"],r["step"]):int(r["guard"]) for r in rows(t.checked(
        REFERENCE/"flags.csv",w["files"]["flags.csv"])) if r["arm"]=="W4"}
    cues={(r["case"],r["event"],r["step"]):r for r in rows(SHORT/"flags.csv")}
    lookup={(r["case"],r["event"],r["seed"],r["arm"]):r for r in rows(SHORT/"transition_details.csv")}
    checks=rows(EXTRA/"short_check.csv")
    t.require(len(checks)==570 and all(int(r["vs_x5"])==0 for r in checks),"Guard reference")
    for (case,num,seed,arm),r in lookup.items():
        if arm!="X0":
            continue
        e=by[num]
        who=e["subject"].split("/")[-1]
        role="target" if num=="15" else "same" if who==people[0] else "reviewed" if who==people[3] else "other"
        def trace(a):
            row=lookup[case,num,seed,a]
            return np.fromstring(row["pre"]+" "+row["trace"],sep=" ",dtype=int)
        raw=trace("X0")
        ix=[(case,num,str(i)) for i in range(32-len(raw),32)]
        pred=four(raw,[cues[k]["risk"]=="True" for k in ix],[int(cues[k]["budget"]) for k in ix],
                  [keep[k] for k in ix])
        for i,a in enumerate(("X0","X3","X5","X5")):
            np.testing.assert_array_equal(pred[i],trace(a))
        event(events,pred,len(raw)-32,e["new"],32,source="SAFER",person=who,role=role,
              clip=num,action=e["action"],case=case,seed=int(seed),shift=0)
    t.require(len(events)==570*4,"Short cohort")
    edits=rows(EXTRA/"edits.csv")
    expected={(int(r["video"]),int(r["seed"])):r for r in rows(EXTRA/"stream_check.csv")}
    for j,who in enumerate(people,1):
        with np.load(LONG/f"video{j}.npz") as f:
            np.testing.assert_array_equal(f["seeds"],seeds)
            p=f["pred"][[0,3,5,0]]
            y=f["y"]
        for r in edits:
            if int(r["video"])==j:
                l=seeds.index(int(r["seed"]))
                k=int(r["index"])
                t.require(p[0,l,k]==int(r["original"]) and p[2,l,k]==int(r["x5"]),"Long edit")
                p[3,l,k]=int(r["guarded"])
        for l,seed in enumerate(seeds):
            for c,key in enumerate(("correct_walk","correct_stand")):
                t.require(((p[3,l]==c)&(y==c)).sum()==int(expected[j,seed][key]),"Guard mismatch")
            control(controls,p[:,l],y,source="SAFER",person=who,clip=j,seed=seed,
                    role={1:"same",4:"reviewed"}.get(j,"other"))


def external(folder,events,controls,quality,seeds,args):
    receipt=t.read(folder/"verification.json")
    task=receipt["task"]
    t.require(folder.parent==ROOT.resolve() and task in ("xrf","msr") and receipt["status"]=="PASS"
              and not receipt["test_used"] and receipt["engine"]==t.REV and receipt["reference"]==LOCK,"Cache")
    for k,v in receipt["files"].items():
        t.checked(folder/k,v)
    for k,v in receipt["code"].items():
        t.checked(t.HERE/(k+".py"),v)
    paths=videos(task)
    for i,(p,row) in enumerate(zip(paths,t.read(folder/"progress.json"),strict=True)):
        t.require(row["index"]==i and p.stem==row["clip"] and row["sha"]==t.checksum(p),"Source drift")
        who,anchor,walk=labels(task,i,p.stem)
        fps=int(row["fps"])
        with np.load(folder/f"take_{i:02}.npz") as f:
            track,idx=resample(f,row["frames"],fps)
        # Footage on either side of the boundary is retained. Do not reset there.
        a=int(np.searchsorted(idx,anchor if anchor is not None else walk[0]))
        for case in ("clean","pose"):
            if case=="pose" and i>=10 and task=="msr":
                continue
            r=dict(track,x=track["x"].copy())
            if case=="pose":
                r["x"][a-4:a+4]=0
            pred,risk,guard=decision(r,idx,fps,*args)
            t.require(((pred>=0)==(pred[0,0]>=0)).all(),"Coverage drift")
            info=dict(source=task,person=who,role="external",clip=i)
            quality.append(dict(**info,case=case,frames=row["frames"],fps=fps,anchor=anchor,
                follow=len(idx)-a,detected=row["detected"],ticks=len(idx),outputs=(pred[0,0]>=0).sum(),
                ids=len(set(track["tid"])-{-1}),risk=risk,guard=guard,
                edited_x3=(pred[1]!=pred[0]).sum(),edited_x5=(pred[2]!=pred[0]).sum(),
                edited_guard=(pred[3]!=pred[0]).sum()))
            for l,seed in enumerate(seeds):
                q=pred[:,l]
                if walk and case=="clean":
                    y=np.where((idx>=walk[0])&(idx<walk[1]),0,-1)
                    control(controls,q,y,**dict(info,role="direct" if i==3 else "walk"),seed=seed)
                if anchor is not None:
                    for shift in ((-1,0,1) if case=="clean" else (0,)):
                        at=int(np.searchsorted(idx,anchor+shift))
                        for h in (20,32):
                            event(events,q,at,1,h,**info,action="Sitting->Standing",
                                  case=case,seed=seed,shift=shift)
                elif i==3:
                    event(events,q,a,0,20,**info,action="Sitting->Walking",case=case,seed=seed,shift=0)
    return task,t.checksum(folder/"verification.json")


def audit(out,ref,folders):
    from cross_rise_report import report
    seeds=ref["seeds"]
    w=t.read(t.checked(REFERENCE/"verification.json",WLOCK))
    old=t.read(t.checked(V/"verification.json",w["reference"]))
    heads=t.read(t.checked(V/"release.json",old["files"]["release.json"]))
    orig,subjects,info=training()
    t.require(all(heads[k]==v for k,v in orig.items()) and info==w["training"],"Frozen heads")
    events,controls,quality=[],[],[]
    safer(events,controls,subjects,seeds)
    _,_,a,model,baseline,_=cohort()
    models,*aux=weights()
    t.require(seeds==a["seeds"]==[m["training_seed"] for m in models],"Seed drift")
    torch.set_float32_matmul_precision("high")
    args=([predictor(m) for m in models],aux,model,baseline,heads)
    cache=dict(external(p,events,controls,quality,seeds,args) for p in folders)
    t.require(len(folders)==2 and set(cache)=={"xrf","msr"} and len(quality)==68,"Incomplete cohort")
    for name,items in (("events",events),("controls",controls),("quality",quality)):
        write_rows(out/(name+".csv"),items)
    report(out,events,controls,quality)
    return dict(seeds=seeds,device=torch.cuda.get_device_name(0),cache=cache,
                catalog=t.checksum(T/"events.json"),arms=ARMS,observations=len(events))
