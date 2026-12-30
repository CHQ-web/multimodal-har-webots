"""Real SAFER switch replay, stable controls and distinct early getting-up windows."""
import numpy as np
from semantic_r_speed import inputs,windows,forward,S,T,C,t,confirm,write_rows
from semantic_t_policy import pose_bank,infer
from semantic_w_policy import ARMS,filter_motion
from semantic_w_eval import finish
from semantic_r_speed import predict,extend
import torch
from diagnose_semantic_walk import rows as csv_rows
from evaluate_stability import E
from semantic_fusion_heads import visual_features
from rise_features import score


def evaluate(arm,x,m,bank,post,cam,nets,aux,model,baseline,heads,length,skip,expected):
    mm,flags=filter_motion(arm,x,m)
    u,v=torch.from_numpy(x).cuda(),torch.from_numpy(mm).cuda()
    v[...,2:4]=0
    logits=np.stack([net(u,v) for net in nets])
    pred,sig=predict(x,mm,logits,*aux[:2])
    stages,_=extend(pred,sig,x,mm,dict(head=aux[2]),length,skip)
    n5=stages[-1].astype(int)
    if arm=="W0":
        np.testing.assert_array_equal(n5.reshape(expected.shape),expected)
    result,pre=finish(arm,x,mm,flags,n5,post,cam,np.zeros(len(x)),model,baseline,bank,heads)
    return result,pre,flags


def controls(out,proof,events,baseline,model,heads,subjects,nets,aux,source):
    # Independent, earlier getting-up frames and 25 non-switch clips are matched against archived N5 outputs.
    ref=t.read(t.checked(C/"verification.json",proof["baseline"]))
    receipt=t.read(T/"verification.json")
    cfg=t.read(t.checked(T/"snapshot/config.json",receipt["snapshot"]["config.json"]))
    catalog=t.read(t.checked(T/"events.json",receipt["files"]["events.json"]))
    ids=[i for i,e in enumerate(catalog) if e["kind"]=="stable"]
    t.require(len(ids)==25 and not subjects.intersection(e["subject"] for e in catalog),"Control leak")
    with np.load(t.checked(cfg["input"],cfg["sha"])) as d:
        idx=np.arange(33)[:,None]+np.arange(32)
        x=d["X"][ids][:,idx].reshape(-1,32,17,4)
        b=d["motion"][ids][:,idx].reshape(-1,32,5)
        b[:,0,:2]=0
    with np.load(t.checked(E/"early.npz",ref["onset"]["sha"])) as e:
        t.require(set(e["events"])<={v["event"] for v in events if v["action"]=="Sitting->Standing"},
                  "Onset mismatch")
        early_x,early_b=e["X"],e["motion"]
    with np.load(t.checked(S/"labels.npz",proof["files"]["labels.npz"])) as f:
        stable=f["event_clean_0"][-1][:,ids,5:].astype(int)
        onset=f["onset"][-1].astype(int)
    rows=[]
    for kind,xx,m,raw in (("stable",x,b,stable),("onset",early_x,early_b,onset)):
        c=np.cumsum(m[...,:2]*[1280,720],axis=1)
        half=m[...,2:4]*[640,360]
        frames=np.broadcast_to(np.arange(32),m.shape[:2])
        d=dict(frame=frames,boxes=np.concatenate([c-half,c+half],2),rgb_ns=frames*40000000)
        bank=pose_bank(xx,frames,d["rgb_ns"],m[...,4]>0)
        post=bank["q"]*score(bank["geo"],model["heads"]["pose"]).clip(-3,3)
        feat,g,_=map(np.asarray,zip(*(visual_features(d,i,u) for i,u in enumerate(m[...,4]>0))))
        cam=g*score(feat,model["heads"]["visual"]).clip(-3,3)
        p=[]
        for i,arm in enumerate(ARMS):
            result,_,_=evaluate(arm,xx,m,bank,post,cam,nets,aux,model,baseline,heads,
                                raw.shape[2],[0]*raw.shape[1],raw)
            p.append(result.reshape(raw.shape))
            for j in range(raw.shape[1]):
                key=catalog[ids[j]]["action"] if kind=="stable" else "getting_up"
                pred=p[i][:,j]
                rows.append(dict(kind=kind,label=key,arm=arm,clip=j,total=pred.size,
                    sitting=(pred==2).sum(),standing=(pred==1).sum(),walking=(pred==0).sum(),
                    new_release=(pred!=p[0][:,j]).sum()))
    orig=[r for r in csv_rows(source/"controls.csv") if r["arm"]=="V5"]
    for r,v in zip([r for r in rows if r["arm"]=="W0"],orig,strict=True):
        t.require(all(str(r[k])==v[k] for k in ("kind","label","clip","sitting","standing","walking")),"Control drift")
    write_rows(out/"controls.csv",rows)


def summarize(rows):
    for case in ("clean","pose"):
        for arm in ARMS:
            subset=[r for r in rows if r["case"]==case and r["arm"]==arm]
            for action in ["all","walk_stand"]+sorted(set(r["action"] for r in subset)):
                chosen=[r for r in subset if action=="all" or r["action"]==action or
                    (action=="walk_stand" and r["action"] in ("Walking->Standing","Standing->Walking"))]
                v=np.array([r["ms"] for r in chosen])
                yield dict(case=case,arm=arm,action=action,events=len(set(r["event"] for r in chosen)),
                    trials=len(v),miss=(v==1280).sum(),mean_ms=v.mean(),median_ms=np.median(v),
                    p95_ms=np.percentile(v,95),within_300=(v<=300).sum(),
                    **{k:sum(r[k] for r in chosen) for k in
                       ("early","any_pre","revert","walk_back","sit8","stand8","walk8")})


def transitions(out,cache,source,baseline,nets,aux,model,heads,subjects):
    proof,ids,events,x,b,skip=inputs()
    t.require(not subjects.intersection(e["subject"] for e in events),"Training subject leak")
    with np.load(cache/"safer.npz") as f:
        np.testing.assert_array_equal(f["ids"],ids)
        pts=f["pts"]
    idx=np.arange(38)[:,None]+np.arange(32)
    stamps=pts[:,idx].reshape(-1,32)
    refs={(r["case"],int(r["seed"]),int(r["event"])):r
          for r in csv_rows(source/"transition_details.csv") if r["arm"]=="V5"}
    t.require(len(refs)==570,"V5 cohort")
    rows=[]
    flags=[]
    for case in ("clean","pose"):
        z=x.copy()
        if case=="pose":
            z[:,33:41]=0
        original=forward(z,b,skip,nets,aux,model)
        with np.load(t.checked(S/"labels.npz",proof["files"]["labels.npz"])) as f:
            expected=f["event_clean_0" if case=="clean" else "event_pose_8"][-1][:,ids,:]
        np.testing.assert_array_equal(original[0].reshape(expected.shape),expected)
        xx,m=windows(z,b,"clean",0)
        bank=pose_bank(xx,stamps,np.rint(stamps*1e6).astype(np.int64),m[...,4]>0)
        for arm in ARMS:
            print(case,arm,flush=True)
            p,pre,diag=evaluate(arm,xx,m,bank,*original[1:],nets,aux,model,baseline,heads,38,skip,expected)
            sequences=p.reshape(expected.shape)
            for i,e in enumerate(events):
                for k in range(skip[i],38):
                    pos=i*38+k
                    flags.append(dict(case=case,arm=arm,event=e["event"],step=k-6,
                        relative_ms=round(pts[i,k+31]-e["start"],3),
                        **{key:int(value[pos]) for key,value in diag.items()},
                        overrides=int((p[:,pos]!=pre[:,pos]).sum())))

            for seed,seq in zip(proof["seeds"],sequences):
                for i,(e,trace) in enumerate(zip(events,seq)):
                    v=trace[6:]
                    k=confirm(v,e["new"],32)
                    start=trace[skip[i]:6]
                    text=" ".join(map(str,v))
                    early=int(trace[5]==e["new"])
                    if arm=="W0":
                        ref=refs[case,seed,e["event"]]
                        t.require(text==ref["trace"] and early==int(ref["early"]) and
                                  ref["pre"]==" ".join(map(str,start)) and int(ref["ms"])==40*k,"V5 trace mismatch")
                    rows.append(dict(case=case,arm=arm,event=e["event"],action=e["action"],seed=seed,
                        ms=40*k,pts_ms=round(pts[i,37+k]-e["start"],3) if k<32 else None,early=early,any_pre=int(np.any(start==e["new"])),
                        revert=int(np.any(v[k+1:]!=e["new"])),walk_back=int(np.any(v[k+1:]==0)),
                        sit8=int((v[:8]==2).sum()),stand8=int((v[:8]==1).sum()),walk8=int((v[:8]==0).sum()),
                        pre=" ".join(map(str,start)),trace=text))
    write_rows(out/"transition_details.csv",rows)
    write_rows(out/"transitions.csv",list(summarize(rows)))
    write_rows(out/"flags.csv",flags)
    controls(out,proof,events,baseline,model,heads,subjects,nets,aux,source)
