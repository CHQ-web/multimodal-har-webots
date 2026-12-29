"""T0-T5 and a constant-weight diagnostic. No validation targets enter inference."""
import numpy as np
from scipy.special import expit
from semantic_three_way import stack_inputs,posture
from semantic_s_policy import gait
from rise_features import fit,score

ARMS=tuple("T"+str(i) for i in range(6))
CONTROL="constant"
JOINTS=[11,12,15,16]


def quality(x,frame,take):
    ii=np.flatnonzero(take)
    ii=ii[np.unique(frame[ii],return_index=True)[1]]
    v=x[ii][:,JOINTS]
    good=(v[...,3]>.5).all(1)
    return [good.sum()/max(1,len(ii)),v[good,:,2].mean() if good.any() else 0.]


def pose_bank(x,frame,stamp,take):
    geo,q=map(np.asarray,zip(*(posture(*r) for r in zip(x,take,frame))))
    swing=np.stack([gait(*r) for r in zip(x,frame,stamp,take)])
    support=np.asarray([quality(*r) for r in zip(x,frame,take)])
    return dict(geo=geo,q=q,swing=swing,support=support)


def sit_x(base,b):
    # A single class-balanced binary model, shared by the five frozen backbones.
    return np.column_stack([np.tile(np.c_[b["geo"],b["q"]],(len(base),1)),
                            np.eye(3)[base.ravel().clip(0,2)]])


def quality_x(name,b,logit):
    if name=="gait":
        return np.c_[b["support"],b["swing"][:,2],abs(logit)]
    return np.c_[b["laser_support"],abs(logit)]


def train_gate(name,x,b,y,tid):
    """A track's gate target uses only cue predictions made without that track."""
    use=(y<2)&np.isfinite(x).all(1)
    if any(len(set(tid[use&(y==k)]))<2 for k in range(2)):
        raise ValueError("Insufficient train tracks")
    strata=np.c_[y,tid]
    held=np.full(len(y),np.nan)
    for track in np.unique(tid[use]):
        tr=use&(tid!=track)
        val=use&(tid==track)
        model=fit(x[tr],y[tr],strata[tr])
        held[val]=score(x[val],model).clip(-3,3)
    correct=((held[use]>0)==y[use]).astype(int)
    if len(set(correct))<2:
        raise ValueError("No variation in held-out correctness")
    features=quality_x(name,b,held)[use]
    gate=fit(features,correct,strata[use])
    return dict(cue=fit(x[use],y[use],strata[use]),gate=gate,
                constant=float(expit(score(features,gate)).mean()),
                n=int(use.sum()),tracks=len(set(tid[use])),correct=int(correct.sum()))


def train(b,base,y,tid):
    if np.any(base<0) or set(y)!={0,1,2}:
        raise ValueError("Incomplete training")
    sit=(y==2).astype(int)
    sit_head=fit(sit_x(base,b),np.tile(sit,len(base)),np.tile(np.c_[sit,tid],(len(base),1)))
    return dict(sit=sit_head,gait=train_gate("gait",b["swing"],b,y,tid),
                laser=train_gate("laser",b["laser_x"],b,y,tid),
                counts=[int((y==j).sum()) for j in range(3)],
                tracks=[len(set(tid[y==j])) for j in range(3)])


def choose(arm,base,post,cam,laser,coef,swing,sit,gate,radar):
    if arm not in ARMS+(CONTROL,):
        raise ValueError(arm)
    if arm=="T5":
        laser=laser*(2*radar)
    scores=stack_inputs(base,post,cam,laser)@coef
    raw=np.where((post==0)&(cam==0)&(laser==0),base,scores.argmax(-1))
    if arm=="T0":
        result=raw
    elif arm in ("T1","T2"):
        scores[...,0]-=.25*swing
        scores[...,1]+=.25*swing
        alt=np.where((post==0)&(cam==0)&(laser==0)&(swing==0),base,scores.argmax(-1))
        result=alt if arm=="T1" else np.where((raw==2)|(alt==2),raw,alt)
    else:
        margin=scores[...,1]-scores[...,0]+(.5 if arm=="T3" else gate)*swing
        result=np.where(sit>0,2,(margin>0).astype(int))
    return np.where(base<0,-1,result)


def infer(arm,b,base,post,cam,laser,coef,heads,audit=None):
    zero=np.zeros_like(post)
    swing=sit=gate=zero
    radar=zero+.5
    if arm!="T0":
        ok=np.isfinite(b["swing"]).all(1)
        swing=np.where(ok,score(b["swing"],heads["gait"]["cue"]).clip(-3,3),0.)
    if arm not in ("T0","T1","T2"):
        sit=score(sit_x(base,b),heads["sit"]).reshape(base.shape)
    if arm in ("T4","T5"):
        gate=np.where(ok,expit(score(quality_x("gait",b,swing),heads["gait"]["gate"])),0.)
    if arm==CONTROL:
        gate=heads["gait"]["constant"]
    if arm=="T5" and "laser_score" in b:
        v=b["laser_score"]
        radar=np.where(np.isfinite(v),expit(score(quality_x("laser",b,v),heads["laser"]["gate"])),.5)
    if audit is not None:
        audit.update(sit=sit,swing=swing,gate=gate,radar=radar)
    return choose(arm,base,post,cam,laser,coef,swing,sit,gate,radar)
