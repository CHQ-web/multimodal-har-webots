"""Causal alternatives for T4's gait contribution. No event labels or seed information."""
import numpy as np
from scipy.special import expit
from semantic_t_policy import quality_x,score,JOINTS
from semantic_y_policy import moving

ARMS=tuple(f"AA{i}" for i in range(6))
LIMIT=240_000_000
RELAXED=480_000_000


def samples(x,frame,take):
    ids=np.flatnonzero(take)
    ids=ids[np.unique(frame[ids],return_index=True)[1]]
    return ids[(x[ids][:,JOINTS,3]>.5).all(1)]


def features(x,ns,use,limit):
    """Identical spectral and spatial features to semantic_s_policy.gait."""
    if len(use)<8 or ns[use[-1]]-ns[use[0]]<600_000_000 or np.diff(ns[use]).max()>limit:
        return np.full(5,np.nan)
    legs=x[use,15:17,:2].astype(float)-x[use,11:13,:2]
    legs-=legs.mean(axis=0)
    l,r=legs[:,0],legs[:,1]
    # Shrink the anti-correlation and periodicity of tiny stationary fluctuations.
    anti=-(l*r).sum()/(np.linalg.norm(l)*np.linalg.norm(r)+len(l)*.01**2)
    swing=l-r
    amp=np.linalg.norm(np.ptp(np.percentile(swing,[10,90],axis=0),axis=0))
    time=(ns[use]-ns[use[0]])/1e9
    freq=np.arange(.6,1.61,.1)
    projection=np.exp(2j*np.pi*freq[:,None]*time)@swing
    power=(abs(projection)**2).sum(1)
    periodic=power.max()/(len(l)*((swing**2).sum()+len(l)*.02**2))
    axis=np.argmax(swing.var(axis=0))
    sign=np.sign(swing[:,axis][np.abs(swing[:,axis])>.025])
    flips=np.count_nonzero(np.diff(sign))/time[-1]
    return np.array([amp,anti,periodic,flips,np.sqrt(np.mean((swing**2).sum(1)))])


def alternatives(x,frame,ns,take):
    use=samples(x,frame,take)
    gap=int(np.diff(ns[use]).max()) if len(use)>1 else 0
    relaxed=features(x,ns,use,RELAXED)
    segment=np.full(5,np.nan)
    # Use the most recent independently qualifying run, never join across a gap.
    for part in reversed(np.split(use,np.flatnonzero(np.diff(ns[use])>LIMIT)+1)):
        segment=features(x,ns,part,LIMIT)
        if np.isfinite(segment).all():
            break
    return gap,relaxed,segment


def contribution(features,support,model):
    cue=score(features,model["cue"]).clip(-3,3)
    b=dict(swing=features,support=support)
    return cue*expit(score(quality_x("gait",b,cue),model["gate"]))


def departure(x,m,frame):
    # Current box motion OR bilateral leg change within the newest five observations.
    if moving(m,len(m)-1):
        return True
    ids=samples(x,frame,m[:,4]>.5)
    ids=ids[ids>=len(m)-5]
    if len(ids)<3:
        return False
    use=x[ids][:,JOINTS,:2]
    rel=(use[:,2]-use[:,0])-(use[:,3]-use[:,1])
    return bool(np.linalg.norm(rel[-1]-rel[0])>.10)


def restore(base,gate,valid,gaps,release,groups):
    """Hold only on an actual long internal gap, after a valid predecessor."""
    out=np.tile(base,(3,1))
    age=np.zeros(len(base),int)
    veto=np.zeros(len(base),bool)
    for group in groups:
        last=-1
        blocked=False
        for i in group:
            if valid[i]:
                last=i
                blocked=False
                continue
            if last<0 or i-last>8 or gaps[i]<=LIMIT:
                last=-1
                continue
            n=i-last
            age[i]=n
            if n<=4:
                out[0,i]=base[last]
            # Higher previous reliability extends the half-life. Longer gaps shorten it.
            half=(2+4*np.clip(gate[last],0,1))*min(1,RELAXED/gaps[i])
            out[1,i]=base[last]*np.exp2(-n/half)
            blocked=blocked or (base[last]>0 and release[i])
            veto[i]=blocked
            if not blocked:
                out[2,i]=out[1,i]
    return out,age,veto


def recover(x,m,frame,ns,bank,diag,model,groups,safe):
    valid=np.isfinite(bank["swing"]).all(1)
    base=diag["swing"]*diag["gate"]
    out=np.tile(base,(6,1))
    gaps=np.zeros(len(x),np.int64)
    release=np.zeros(len(x),bool)
    alt=np.full((2,len(x),5),np.nan)
    for i in np.flatnonzero(~valid & safe):
        gap,u,v=alternatives(x[i],frame[i],ns[i],m[i,:,4]>.5)
        gaps[i]=gap
        if gap>LIMIT:
            alt[:,i]=u,v
            release[i]=departure(x[i],m[i],frame[i])
    for a in range(2):
        ok=np.isfinite(alt[a]).all(1)
        if ok.any():
            out[a+1,ok]=contribution(alt[a,ok],bank["support"][ok],model)
    out[3:],age,veto=restore(base,diag["gate"],valid,gaps,release,groups)
    if not np.all(np.isfinite(out)) or np.any(out[:,valid]!=base[valid]):
        raise ValueError("Unexpected change to valid evidence")
    return out,age,veto,gaps,valid
