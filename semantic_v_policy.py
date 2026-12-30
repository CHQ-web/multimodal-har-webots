"""V-series bounded causal confirmation. No clip IDs or boundary clocks as inputs."""
import numpy as np
from rise_features import fit,score
from semantic_u_policy import features,decide

ARMS=tuple("V"+str(i) for i in range(6))
HIGH=np.log(1.5)


def leg_features(x,m,b):
    """Recent bilateral leg movement, in body heights, with masks for missing joints."""
    v=x[:,-12:]
    hip=v[:,:,11:13,:2]
    keep=(v[:,:,[11,12,15,16],3]>.5).all(2)&(m[:,-12:,4]>.5)
    count=keep.sum(1)
    feet=v[:,:,15:17,:2]-hip
    center=(feet*keep[:,:,None,None]).sum(1)/count.clip(1)[:,None,None]
    both=(feet-center[:,None])*keep[:,:,None,None]
    left,right=both[:,:,0],both[:,:,1]
    anti=-(left*right).sum((1,2))/(np.linalg.norm(left,axis=(1,2))*np.linalg.norm(right,axis=(1,2))+.001)
    delta=left-right
    rms=np.sqrt((delta**2).sum((1,2))/count.clip(1))
    paired=keep[:,:-1]&keep[:,1:]
    speed=(np.linalg.norm(np.diff(delta,axis=1),axis=2)*paired).sum(1)/paired.sum(1).clip(1)
    axis=np.argmax((delta**2).sum(1),axis=1)
    wave=np.take_along_axis(delta,axis[:,None,None],axis=2)[:,:,0]
    turns=((wave[:,1:]*wave[:,:-1]<0)&paired).sum(1)
    bilateral=np.where((count>=6)[:,None],np.c_[anti,rms,speed,turns],np.nan)
    return np.c_[b["knee"],b["direction"][:,-6:],bilateral]


def train_direction():
    from evaluate_stability import C,history,windows
    from continuous_safer import S,t
    from diagnose_semantic_walk import rows
    proof=t.read(S/"verification.json")
    rc=t.read(t.checked(C/"verification.json",proof["baseline"]))
    cases=[e for e in rows(t.checked(C/"selection.csv",rc["files"]["selection.csv"])) if e["status"]=="accepted"]
    with np.load(t.checked(C/"train_rises.npz",rc["files"]["train_rises.npz"])) as f:
        x,m,skip,before=history(C.parent,cases,f["X"],f["motion"])
        y=f["target"]
    t.require(len(y)==40 and before.all() and not any(skip),"Training context")
    parts=[]
    for kind,n in (("clean",0),("pose",8)):
        xx,mm=windows(x,m,kind,n)
        # First 12 target endpoints. Only for fitting the direction classifier.
        sel=np.arange(len(xx))%38
        sel=(sel>=6)&(sel<18)
        xx,mm=xx[sel],mm[sel]
        parts.append(leg_features(xx,mm,features(xx,mm)))
    event=np.tile(np.repeat(np.arange(len(y)),12),2)
    return fit(np.vstack(parts),y[event],np.c_[y[event],event])


def knee_prefix(x,m,head):
    """Reconstruct five trailing scores using only the current 32-step context.
    Shorter prefixes are left padded as missing, never copied from future observations.
    """
    strength=[]
    for lag in range(4,-1,-1):
        if lag:
            z,v=np.zeros_like(x),np.zeros_like(m)
            z[:,lag:],v[:,lag:]=x[:,:-lag],m[:,:-lag]
        else:
            z,v=x,m
        b=features(z,v)
        good=(b["support"]>=26)&(b["recent"]>=2)&np.isfinite(b["knee"][:,1])&(
            np.isfinite(b["knee"]).sum(1)>=2)
        strength.append(np.where(good,score(b["knee"],head),-np.inf))
    return np.stack(strength,axis=1)


def confirm_state(strength):
    """Three nonnegative votes to enter, at least one strong. Hysteresis on exit."""
    active=np.zeros(len(strength),bool)
    for i in range(2,5):
        z=strength[:,i-2:i+1]
        enter=(z.min(1)>=0)&(z.max(1)>=HIGH)
        active=enter|(active&(z[:,-1]>=-HIGH))
    return active


def prepare(x,m,heads,arm=None):
    b=features(x,m)
    if arm!="V0":
        b["votes"]=knee_prefix(x,m,heads["knee"])
    if arm in (None,"V4","V5"):
        b["legs"]=score(leg_features(x,m,b),heads["legs"]).clip(-3,3)
        b["restored"]=((x[:,-10:-2,:,3].sum(2)<6).sum(1)>=4)&(
            (x[:,-2:,:,3].sum(2)>=6).all(1))
    return b


def policy(arm,raw,n5,sit,b,heads):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm=="V0":
        return decide("U2",raw,n5,sit,b,heads)
    s=b["votes"]
    active=(s[:,-3:]>=0).all(1) if arm=="V1" else confirm_state(s)
    direct=score(b["direction"],heads["direction"]).clip(-3,3)
    candidate=np.where(n5==2,(direct>0).astype(int),n5)
    # Guard only the initial release, so sustained walking is not blocked indefinitely.
    initial=~(s[:,:2]>=0).all(1)
    if arm=="V3":
        candidate=np.where(initial&(candidate==0)&(direct>-np.log(3)),1,candidate)
    if arm in ("V4","V5"):
        vote=np.where(n5==1,1.,np.where(n5==0,-1.,0.))
        evidence=.5*direct+b["legs"]+.5*vote
        candidate=(evidence>0).astype(int)
        if arm=="V5":
            # Short gaps: demand two newly visible frames, positive knee evidence
            # and directional agreement. Weak complete-data cues need an extra vote.
            recent=b["restored"]&(s[:,-1]>=0)
            weak=(abs(evidence)<.35)&(s[:,-1]<HIGH)&(sit>1)
            active=(active&(~weak|(s[:,1:]>=0).all(1)))|(recent&(abs(evidence)>=.35))
            # Require corroboration to start walking immediately after a rise.
            walk=(evidence<-.65)&((b["legs"]<0)|(direct<-1))
            candidate=np.where(initial&~walk,1,candidate)
    return np.where((raw==2)&(n5>=0)&active,candidate,raw)
