"""Causal post-rise evidence on the same trailing 32-step window as T4."""
import numpy as np
from rise_features import fit,score

ARMS=tuple("U"+str(j) for j in range(6))
NAMES=("hip","knee","torso","joint")


def mean(z,valid,n):
    count=valid.sum(1)
    return np.where(count>=n,np.where(valid,z,0.).sum(1)/np.maximum(1,count),np.nan)


def features(x,m):
    """No transition clock. Image y increases downwards. Use height-normalized motion."""
    if x.shape[1:]!=(32,17,4) or m.shape!=(len(x),32,5):
        raise ValueError("Expected 32 steps")
    h=m[:,:,3].astype(float)
    observed=(m[:,:,4]>.5)&(h>0)
    center=np.cumsum(m[:,:,1].astype(float),axis=1)
    xy=x[...,:2].astype(float)
    visible=(x[...,3]>.5)&observed[...,None]
    hip=xy[:,:,11:13,1].mean(2)
    shoulder=xy[:,:,5:7,1].mean(2)
    hips=visible[:,:,11:13].all(2)
    trunk=visible[:,:,5:7].all(2)&hips
    # The proxy is a torso midpoint. It is not a biomechanical centre of mass.
    def movement(a,valid):
        y=center+a*h
        ok=valid[:,1:]&valid[:,:-1]
        height=(h[:,1:]+h[:,:-1])/2
        v=-np.diff(y,axis=1)/np.maximum(height,.01)*25
        parts=[mean(v[:,-k:],ok[:,-k:],max(2,k//3)) for k in (4,10,20,31)]
        return np.stack(parts,1)

    def trend(a,valid):
        first=mean(a[:,:8],valid[:,:8],3)
        mid=mean(a[:,12:20],valid[:,12:20],3)
        end=mean(a[:,-6:],valid[:,-6:],2)
        return np.c_[first,end,end-first,end-mid]

    u=xy[:,:,11:13]-xy[:,:,13:15]
    v=xy[:,:,15:17]-xy[:,:,13:15]
    denom=np.linalg.norm(u,axis=3)*np.linalg.norm(v,axis=3)
    ok=visible[:,:,11:13]&visible[:,:,13:15]&visible[:,:,15:17]&(denom>.001)
    angle=np.arccos(np.clip((u*v).sum(3)/np.maximum(1e-8,denom),-1,1))/np.pi
    knee=np.where(ok,angle,0.).sum(2)/np.maximum(1,ok.sum(2))
    hip_v=movement(hip,hips)
    extend=trend(knee,ok.any(2))
    middle=movement((hip+shoulder)/2,trunk)
    height=trend(np.log(np.maximum(h,.01)),observed)
    torso=np.c_[middle,trend(hip-shoulder,trunk),height[:,2:]]
    joint=np.c_[hip_v,extend,torso]
    # Lateral travel and changing ankle spacing help identify departures into walking.
    ankles=visible[:,:,15:17].all(2)
    gap=abs(xy[:,:,15,0]-xy[:,:,16,0])
    travel=np.abs(m[:,1:,0])*1280/720/np.maximum(.01,h[:,1:])
    lateral=np.stack([mean(travel[:,-k:],(observed[:,1:]&observed[:,:-1])[:,-k:],k//2)
                      for k in (6,16)],1)
    return dict(hip=hip_v,knee=extend,torso=torso,joint=joint,
                direction=np.c_[joint,lateral,trend(gap,ankles)],
                recent=hips[:,-6:].sum(1),support=observed.sum(1))


def train(x,m,target,stable,subject):
    """Equal class mass. Split the negative stratum between transitions and stable subjects."""
    from evaluate_stability import windows
    pairs=[]
    tags=[]
    for case,n in (("clean",0),("pose",8)):
        a,b=windows(x,m,case,n)
        ids=np.arange(len(a))
        sel=ids%38<18
        pairs.append(features(a[sel],b[sel]))
        tags.append(np.c_[ids[sel]//38,ids[sel]%38>=6])
    event,y=np.concatenate(tags).T
    post=y==1
    models={}
    for name in NAMES:
        a=np.concatenate([p[name] for p in pairs])
        xx=np.vstack([a,stable[name]])
        # Strata 0/1 are post-rise (walking/standing), 2 is pre-boundary, 3 stable.
        groups=np.vstack([np.c_[np.where(post,target[event],2),event],
                          np.c_[np.full(len(subject),3),subject]])
        models[name]=fit(xx,np.r_[y,np.zeros(len(subject))],groups)
    direct=np.concatenate([p["direction"] for p in pairs])[post]
    z=target[event[post]]
    models["direction"]=fit(direct,z,np.c_[z,event[post]])
    return models


def decide(arm,raw,n5,sit,b,heads):
    """Only reconsider a current Sitting decision. No retrospective changes."""
    if arm=="U0":
        return raw
    if arm not in ARMS:
        raise ValueError(arm)
    name=NAMES[min(int(arm[1]),4)-1]
    x=b[name]
    s=score(x,heads[name])
    direct=score(b["direction"],heads["direction"]).clip(-3,3)
    enough=(b["support"]>=26)&(b["recent"]>=2)&(np.isfinite(x).sum(1)>=2)
    # A standing/walking N5 output supplies direction when available.
    candidate=np.where(n5==2,(direct>0).astype(int),n5)
    release=s>=0
    if arm=="U5":
        # Require visible upward motion or extension. Increase evidence required for
        # a strong seated prior or when the older backbone still reports Sitting.
        dynamic=((b["hip"][:,2]>.055)|(b["torso"][:,2]>.055)|
                 (b["knee"][:,2]>.08)|(b["torso"][:,-2]>.08))
        confidence=np.clip(sit,0,3)
        threshold=.35*confidence+np.where(n5==2,.65,-.65)
        release=dynamic&(s>=threshold)
        # A strong direction logit may offset an isolated contrary frame vote.
        candidate=(direct+np.where(n5==1,1.,np.where(n5==0,-1.,0.))>0).astype(int)
    return np.where((raw==2)&(n5>=0)&enough&release,candidate,raw)
