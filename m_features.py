"""Causal Walking vs Standing residuals. Never override a Sitting decision."""
import numpy as np

ARMS={"M1":[0],"M2":[1],"M3":[2],"M4":[0,1,2]}


def paired(ok):
    return ok[:,1:] & ok[:,:-1]


def block(v,ok):
    out=[]
    for n in (4,8,16):
        mask=ok[:,-n:]
        count=mask.sum(1)
        d=np.where(mask,v[:,-n:],0)
        for values in (d,np.abs(d)):
            out.append(np.where(count>=n//2,values.sum(1)/count.clip(1),np.nan))
    return np.stack(out,1)


def features(x,m):
    xy=x[...,:2]
    seen=x[...,3]>.5
    box=paired(m[...,4]>.5)
    torso=[5,6,11,12]
    y=xy[:,:,torso,1].mean(2)*m[:,:,3]
    vertical=block(m[:,1:,1]+np.diff(y,axis=1),box & paired(seen[:,:,torso].all(2)))
    changes=[]
    for i,j,k in ((5,11,13),(11,13,15)):
        speeds=[]
        for side in (0,1):
            a,b,c=i+side,j+side,k+side
            u=xy[:,:,a]-xy[:,:,b]
            w=xy[:,:,c]-xy[:,:,b]
            valid=seen[:,:,[a,b,c]].all(2) & ((u*u).sum(2)>1e-8) & ((w*w).sum(2)>1e-8)
            angle=np.arctan2(abs(u[...,0]*w[...,1]-u[...,1]*w[...,0]),(u*w).sum(2))
            speeds.append(block(np.diff(angle,axis=1),paired(valid)))
        v=np.stack(speeds)
        count=np.isfinite(v).sum(0)
        changes.append(np.where(count,np.nansum(v,0)/count.clip(1),np.nan))
    dx,dy=m[:,1:,0],m[:,1:,1]
    direction=np.hstack([block(dx,box),block(dy,box),
                         block(dx/(abs(dx)+abs(dy)+1e-5),box)])
    return vertical,np.hstack(changes),direction


def design(f,arm):
    return np.hstack([f[i] for i in ARMS[arm]])


def scale(x,mu,sd):
    return np.nan_to_num((x-mu)/sd).clip(-5,5)


def fit(f,y,domain,arm):
    x=design(f,arm)
    take=(y<2) & np.isfinite(x).any(1)
    x,y,d=x[take],y[take].astype(float),domain[take]
    mu=np.nanmean(x,0)
    sd=np.nanstd(x,0).clip(1e-7)
    a=np.column_stack([np.ones(len(x)),scale(x,mu,sd)])
    weights=np.zeros(len(y))
    for source in np.unique(d):
        for label in (0,1):
            ids=(d==source)&(y==label)
            weights[ids]=.25/int(ids.sum())
    beta=np.zeros(a.shape[1])
    penalty=np.eye(len(beta))*.01
    penalty[0,0]=0
    for _ in range(40):
        p=1/(1+np.exp(-(a@beta).clip(-40,40)))
        h=a.T@((weights*p*(1-p))[:,None]*a)+penalty
        delta=np.linalg.solve(h,a.T@(weights*(p-y))+penalty@beta)
        beta-=delta
        if abs(delta).max()<1e-8:
            return dict(mu=mu.tolist(),sd=sd.tolist(),beta=beta.tolist(),n=len(y))
    raise ValueError("Logistic fit failed")


def classify(logits,f,heads):
    base=logits.argmax(-1)
    yield "M0",base
    for arm,h in heads.items():
        x=design(f,arm)
        a=scale(x,h["mu"],h["sd"])
        r=(h["beta"][0]+a@h["beta"][1:]).clip(-3,3)
        r=np.where(np.isfinite(x).any(1),r,0.)
        pred=np.where(base==2,2,(logits[...,1]-logits[...,0]+r>0).astype(int))
        yield arm,pred
