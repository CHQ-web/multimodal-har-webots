"""Window-local causal S interventions. The class order is Walk, Stand, Sit."""
import numpy as np
from semantic_three_way import stack_inputs
from semantic_fusion_heads import visual_features
from rise_features import score,fit

ARMS=tuple("S"+str(i) for i in range(6))


def smooth(x,frame,ns,take):
    """EMA of visible joints only. No lookahead, no filling a missing observation."""
    a=x.copy()
    prev=None
    for i in range(len(x)):
        if not take[i]:
            prev=None
            continue
        if prev is not None:
            if frame[i]==frame[prev]:
                a[i]=a[prev]
                continue
            dt=(int(ns[i])-int(ns[prev]))/1e9
            if 0<dt<=.11:
                keep=(x[i,:,3]>.5)&(x[prev,:,3]>.5)
                w=np.exp(-dt/.070)
                a[i,keep,:2]+=w*(a[prev,keep,:2]-a[i,keep,:2])
        prev=i
    return a


def compensate(box,frame,flow):
    """Correct the foot-motion evidence only. No changes to tracking, crop or K3."""
    fresh=np.r_[False,np.diff(frame)!=0]
    valid=fresh&(flow[:,2]>=8)
    ratio=valid.sum()/max(1,fresh.sum())
    delta=np.where(valid[:,None],flow[:,:2],0.)
    if ratio<.8:
        return box,ratio
    return box-np.tile(np.cumsum(delta,axis=0),(1,2)),ratio


def camera(box,frame,ns,take,flow):
    corrected,r=compensate(box,frame,flow)
    d=dict(boxes=corrected[None],frame=frame[None],rgb_ns=ns[None])
    x,g,_=visual_features(d,0,take)
    return x,g,r


def gait(x,frame,ns,take):
    """Bilateral swing in 2D, using the actual clock rather than the padded grid."""
    ids=np.flatnonzero(take)
    ids=ids[np.unique(frame[ids],return_index=True)[1]]
    use=ids[(x[ids][:,[11,12,15,16],3]>.5).all(1)]
    if len(use)<8 or ns[use[-1]]-ns[use[0]]<600000000 or np.diff(ns[use]).max()>240000000:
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


def displacement(pos,stamp,take):
    """World-frame L8 returns. Robust slope, endpoint displacement and residual."""
    ids=np.flatnonzero(take)
    ids=ids[np.unique(stamp[ids],return_index=True)[1]]
    if len(ids)<6 or stamp[ids[-1]]-stamp[ids[0]]<500000000:
        return np.full(4,np.nan)
    t=(stamp[ids]-stamp[ids[0]])/1e9
    p=pos[ids].astype(float)
    u,v=np.where(t[None,:]-t[:,None]>=.20)
    speed=np.median((p[v]-p[u])/(t[v]-t[u])[:,None],axis=0)
    err=p-t[:,None]*speed
    residual=np.median(np.linalg.norm(err-np.median(err,axis=0),axis=1))
    k=max(2,len(t)//4)
    net=np.linalg.norm(np.median(p[-k:],axis=0)-np.median(p[:k],axis=0))
    return np.log1p([np.linalg.norm(speed),net,net/(np.median(t[-k:])-np.median(t[:k])),residual])


def heads_for(bank,y,track,train):
    heads={}
    for name,x in bank.items():
        use=train&(y<2)&np.isfinite(x).all(1)
        counts=[int((use&(y==j)).sum()) for j in (0,1)]
        tracks=[len(set(track[use&(y==j)])) for j in (0,1)]
        if min(tracks)<2 or min(counts)<3:
            raise ValueError(f"Insufficient {name} support {counts} {tracks}")
        heads[name]=dict(head=fit(x[use],y[use],np.column_stack([y[use],track[use]])),
                         counts=counts,tracks=tracks)
    return heads


def evidence(x,h):
    return np.where(np.isfinite(x).all(1),score(x,h["head"]).clip(-3,3),np.nan)


def fuse(arm,raw,filtered,cam,laser,gate,corrected,swing,robust,coef):
    if arm not in ARMS:
        raise ValueError(arm)
    base,post=filtered if arm in ("S1","S5") else raw
    if arm in ("S2","S5"):
        cam=corrected
    if arm in ("S4","S5"):
        laser=np.where(np.isfinite(robust),gate*robust,laser)
    z=stack_inputs(base,post,cam,laser)@coef
    g=np.nan_to_num(swing) if arm in ("S3","S5") else np.zeros_like(cam)
    # Half a clipped binary logit in the Standing-minus-Walking margin.
    z[...,0]-=.25*g
    z[...,1]+=.25*g
    use=(base>=0)&((post!=0)|(cam!=0)|(laser!=0)|(g!=0))
    return np.where(use,z.argmax(-1),base),z
