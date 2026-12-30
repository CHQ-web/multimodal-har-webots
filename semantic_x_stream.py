"""Continuous transfer check. Use frozen P4 routes without resetting on action boundaries."""
import numpy as np
import torch
from evaluate_p import candidates,inputs,POOL,route,windows,t,predict,score,phase_features,run
from semantic_w_eval import finish,filter_motion
from semantic_t_policy import pose_bank
from semantic_fusion_heads import visual_features
from semantic_x_policy import evidence,apply,ARMS
from continuous_metrics import boundaries
from train_safer_gcn_tcn import write_rows

ROOT=t.RESULTS/"p_continuity/run_20261226_232941"
REF=ROOT/"comparison_20261227_001926"
LOCK="9047d603959e98790a772e54e121a1446a6d4ef25438eb8a8cc5ad8ebf243716"


def decision(r,pts,nets,aux,model,baseline,heads):
    ends,x,m=windows(r)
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
        idx=ends[sl,None]+np.arange(-31,1)
        ns=np.rint(pts[idx]*1e6).astype(np.int64)
        ok=m[sl,:,4]>.5
        bank=pose_bank(x[sl],idx,ns,ok)
        post=bank["q"]*score(bank["geo"],model["heads"]["pose"]).clip(-3,3)
        d=dict(frame=idx,rgb_ns=ns,boxes=r["box"][idx])
        feat,g,_=map(np.asarray,zip(*(visual_features(d,i,u) for i,u in enumerate(ok))))
        cam=g*score(feat,model["heads"]["visual"]).clip(-3,3)
        pred[:,sl],_=finish("W4",x[sl],mm[sl],{},base[:,sl],post,cam,np.zeros(len(ok)),
                            model,baseline,bank,heads)
    result=np.full((len(ARMS),len(nets),len(pts)),-1,dtype=np.int8)
    result[:,:,ends]=apply(pred,signal,chunks)
    return result


def stream(out,nets,aux,model,baseline,heads,seeds):
    ref=t.read(t.checked(REF/"verification.json",LOCK))
    proof=t.read(t.checked(ROOT/"verification.json",ref["reference"]))
    for q in (ref,proof):
        t.require(q["status"]=="PASS" and not q["test_used"] and q["engine"]==t.REV,"Bad P4 proof")
    t.require(proof["prior"]==t.checksum(POOL/"verification.json") and ref["seeds"]==seeds,"P4 drift")
    for k,h in ref["code"].items():
        t.checked(t.HERE/k,h)
    counts=[]
    events=[]
    frames=0
    for j,(s,d) in enumerate(inputs()):
        print("Stream",j+1,flush=True)
        frames+=len(d["y"])
        r=route(d,candidates(ROOT,proof,j,d),"P4")
        name=f"video{j+1}.npz"
        with np.load(t.checked(REF/name,ref["files"][name])) as f:
            for k,u in (("track","segment"),("tid","tid")):
                np.testing.assert_array_equal(r[u],f[k][-1])
            np.testing.assert_array_equal(f["y"],d["y"])
            mask=f["pred"][-1]>=0
        p=decision(r,d["pts"],nets,aux,model,baseline,heads)
        t.require((mask==(p>=0)).all(),"Coverage drift")
        np.savez_compressed(out/name,pred=p,arms=ARMS,seeds=seeds,y=d["y"],pts=d["pts"])
        for a,arm in enumerate(ARMS):
            for u,seed in enumerate(seeds):
                pred=p[a,u]
                refp=p[0,u]
                y=d["y"]
                ok=(pred>=0)&(y>=0)
                adj=ok[1:]&ok[:-1]&(np.diff(d["segment"])==0)&(np.diff(r["segment"])==0)
                counts.append(dict(video=j+1,arm=arm,seed=seed,scored=ok.sum(),labelled=(y>=0).sum(),
                    walk=((y==0)&ok).sum(),correct_walk=((y==0)&(pred==0)).sum(),
                    stand=((y==1)&ok).sum(),correct_stand=((y==1)&(pred==1)).sum(),
                    sit=((y==2)&ok).sum(),correct_sit=((y==2)&(pred==2)).sum(),
                    changes=(adj&(np.diff(pred)!=0)).sum(),held=(pred!=refp).sum(),
                    losses=(ok&(pred!=y)&(refp==y)).sum(),gains=(ok&(pred==y)&(refp!=y)).sum()))
                for event in boundaries(pred,d["pts"],r["segment"],s["events"]):
                    events.append(dict(video=j+1,arm=arm,seed=seed,**event))
    t.require(frames==51638 and len(counts)==120,"Unexpected stream cohort")
    write_rows(out/"continuous.csv",counts)
    write_rows(out/"stream_events.csv",events)
    return dict(source=LOCK,frames=frames)
