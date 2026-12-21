"""Causal features and two training-only binary heads for post-rise discrimination."""
import numpy as np
from m_features import features,design,paired,scale


def describe(x,m):
    legacy=features(x,m)
    columns=[design(legacy,"M4")]
    box=paired(m[:,:,4]>.5)
    def add(series,valid):
        for length in (8,31):
            mask=valid[:,-length:]
            values=np.where(mask,series[:,-length:],0)
            count=mask.sum(1)
            for v in (values,abs(values)):
                columns.append(np.where(count>=length/3,v.sum(1)/count.clip(1),np.nan)[:,None])

    # Image-relative displacement of the hips vs feet. Never span a masked frame.
    for ids in ([11,12],[15],[16]):
        ok=box & paired((x[:,:,ids,3]>.5).all(2))
        for axis,ratio in enumerate((720/1280,1)):
            center=x[:,:,ids,axis].mean(2)*m[:,:,3]*ratio
            add(np.diff(center,axis=1)+m[:,1:,axis],ok)
    ankles=abs(x[:,:,15,0]-x[:,:,16,0])
    add(np.diff(ankles,axis=1),paired((x[:,:,15:17,3]>.5).all(2)))
    add(m[:,1:,1],box)
    add(m[:,1:,0],box)
    return legacy,np.hstack(columns)


def fit(x,y,groups):
    # Equal mass per stratum and equal event weight inside each transition stratum.
    w=np.zeros(len(y))
    for key in np.unique(groups[:,0]):
        take=groups[:,0]==key
        _,inverse,counts=np.unique(groups[take,1],return_inverse=True,return_counts=True)
        w[take]=1/(len(counts)*counts[inverse])
    w/=w.sum()
    ok=np.isfinite(x)
    denom=(ok*w[:,None]).sum(0).clip(1e-10)
    mu=np.nansum(x*w[:,None],0)/denom
    sd=np.sqrt(np.nansum((x-mu)**2*w[:,None],0)/denom).clip(1e-6)
    a=np.column_stack([np.ones(len(y)),scale(x,mu,sd)])
    beta=np.zeros(a.shape[1])
    penalty=np.eye(len(beta))*.03
    penalty[0,0]=0
    for _ in range(60):
        p=1/(1+np.exp(-np.clip(a@beta,-40,40)))
        h=a.T@((w*p*(1-p))[:,None]*a)+penalty
        step=np.linalg.solve(h,a.T@(w*(p-y))+penalty@beta)
        beta-=step
        if abs(step).max()<1e-7:
            return dict(mu=mu.tolist(),sd=sd.tolist(),beta=beta.tolist())
    raise ValueError("No convergence")


def train(d,x,m,target):
    from evaluate_m import CASES,rolling
    ids=np.flatnonzero(d["y"]<2)
    stable=describe(d["X"][ids],d["motion"][ids])[1]
    labels=d["y"][ids]
    groups=np.column_stack([labels,ids])
    rows=[]
    for source,n in CASES:
        z,b,_=rolling(x,m,source,n)
        # Eight post-return ticks. No ambiguous getting_up frame has a target.
        idx=(np.arange(len(x))[:,None]*33+1+n//2+np.arange(8)).flatten()
        rows.append(describe(z[idx],b[idx])[1])
    event=np.tile(np.repeat(np.arange(len(x)),8),len(rows))
    y=np.r_[labels,target[event]]
    strata=np.vstack([groups,np.column_stack([2+target[event],event])])
    a=np.vstack([stable,*rows])
    return dict(gate=fit(a,(strata[:,0]>=2).astype(float),strata),
                expert=fit(a,y,strata),stable=len(ids),augmented=len(event))


def score(x,h):
    return h["beta"][0]+scale(x,h["mu"],h["sd"])@h["beta"][1:]


def predict(z,b,logits,m4,heads):
    from m_features import classify
    legacy,x=describe(z,b)
    base=dict(classify(logits,legacy,{"M4":m4}))["M4"]
    g=score(x,heads["gate"])
    s=score(x,heads["expert"])
    # Fixed thresholds. Require recent observation and a confident rise.
    recent=(b[:,-4:,4]>.5).sum(1)>=2
    active=recent & (g>=np.log(1.5)) & (base!=2)
    margin=logits[...,1]-logits[...,0]
    n1=np.where(active,(margin+s.clip(-3,3)>0).astype(int),base)
    n2=np.where(active & (abs(s)>=np.log(2)),(s>0).astype(int),base)
    return np.stack([base,n1,n2]).astype(np.uint8),np.stack([g,s,recent])
