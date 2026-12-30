"""Causal post-confirmation protection. State is local to one contiguous track and seed."""
import numpy as np
from semantic_w_policy import SCALE

ARMS=tuple("X"+str(i) for i in range(6))


def evidence(x,m,flags):
    """Four recent inter-frame displacements and a masked, bilateral leg change."""
    height=np.maximum(m[:,-1,3]*720,40)
    delta=m[:,-4:,:2]*SCALE
    travel=np.linalg.norm(delta.sum(1),axis=1)/height
    path=np.linalg.norm(delta,axis=2).sum(1)/height
    straight=travel/np.maximum(path,.001)
    present=(m[:,-5:,4]>.5).all(1)
    joints=x[:,-5:]
    valid=(joints[:,:,[11,12,15,16],3]>.5).all(2)
    leg=joints[:,:,15:17,:2]-joints[:,:,11:13,:2]
    rel=leg[:,:,0]-leg[:,:,1]
    swing=np.linalg.norm(rel[:,-1]-rel[:,0],axis=1)
    stride=valid[:,0]&valid[:,-1]&(valid.sum(1)>=4)&(swing>.10)
    fast=(travel>=.10)&(straight>=.70)
    # Missing boxes bypass the hold. Missing ankles alone are not walking evidence.
    release=(~present)|fast|stride
    budget=np.where(release,0,np.where((travel>=.06)&(straight>=.60),1,2))
    return dict(risk=flags["decay"].astype(bool),budget=budget,travel=travel,
                stride=stride,fast=fast,valid=present)


def hold(arm,raw,risk,budget):
    """Only raw consecutive Standing can arm the filter. Never feed held votes back."""
    if arm not in ARMS or len(raw)!=len(risk) or len(raw)!=len(budget):
        raise ValueError("Inconsistent input")
    result=np.array(raw,copy=True)
    if arm=="X0":
        return result
    scoped=arm in ("X3","X5")
    adaptive=arm in ("X4","X5")
    standing=opposition=0
    expires=last_risk=-100
    for i,p in enumerate(raw):
        if p not in (0,1):
            standing=opposition=0
            expires=last_risk=-100
            continue
        if risk[i]:
            last_risk=i
        if p==1:
            standing+=1
            opposition=0
            if standing>=3 and (not scoped or i-last_risk<6):
                expires=i+12
            continue
        standing=0
        opposition+=1
        limit=budget[i] if adaptive else (1 if arm=="X1" else 2)
        if i<=expires and opposition<=limit:
            result[i]=1
        else:
            expires=-100
    return result


def apply(raw,signal,chunks):
    """Each slice contains a contiguous series. Omitted warm-up entries are never scored."""
    out=np.repeat(raw[None],len(ARMS),axis=0)
    for ix in chunks:
        for j in range(len(raw)):
            for k,arm in enumerate(ARMS[1:],1):
                out[k,j,ix]=hold(arm,raw[j,ix],signal["risk"][ix],signal["budget"][ix])
    changed=out!=raw
    if np.any(changed&((raw!=0)|(out!=1))):
        raise AssertionError("Illegal edit")
    return out
