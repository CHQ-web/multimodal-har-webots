"""Train-only geometry, track-held-out reliability gate, and three-class stacking."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from rise_features import fit,score

ARMS=("M1","M3","M4","M7","M8","M9","M10")


def posture(x,accepted,frames):
    # COCO 17, both image axes scaled by box height. Count each native image once.
    ids=np.flatnonzero(accepted)
    _,first=np.unique(frames[ids],return_index=True)
    x=x[ids[first]]
    sides=[]
    for j in (0,1):
        a,b,c,d=x[:,[5+j,11+j,13+j,15+j]].transpose(1,0,2)
        trunk=b[:,:2]-a[:,:2]
        thigh=c[:,:2]-b[:,:2]
        shin=d[:,:2]-c[:,:2]
        norm=lambda u: np.maximum(np.linalg.norm(u,axis=1),1e-5)
        cosine=lambda u,v: (u*v).sum(1)/(norm(u)*norm(v))
        upper=(a[:,3]>.5)&(b[:,3]>.5)&(c[:,3]>.5)&(norm(trunk)>.03)&(norm(thigh)>.02)
        full=upper&(d[:,3]>.5)&(norm(shin)>.02)
        first_part=np.stack([cosine(trunk,thigh),trunk[:,1]/norm(trunk),
                       thigh[:,1]/norm(thigh),thigh[:,1]/norm(trunk)],axis=1)
        second_part=np.stack([cosine(thigh,shin),norm(thigh+shin)/(norm(thigh)+norm(shin)),
                      (thigh[:,1]+shin[:,1])/norm(trunk)],axis=1)
        sides.append((first_part,second_part,upper,full))
    valid=sides[0][2]|sides[1][2]
    rate=valid.sum()/max(len(valid),1)
    values=[]
    for k in range(2):
        observations=np.concatenate([s[k][s[k+2]] for s in sides])
        values.extend(np.median(observations,axis=0) if len(observations)>=3 else
                      np.full(observations.shape[1],np.nan))
    return np.array(values),float(min(1.,rate/.6) if valid.sum()>=3 else 0.)


def balance(y,tracks):
    w=np.zeros(len(y))
    for label in np.unique(y):
        sel=y==label
        _,inv,n=np.unique(tracks[sel],return_counts=True,return_inverse=True)
        w[sel]=1/(len(n)*n[inv])
    return w/w.sum()


def fit_heads(bank,y,track,train):
    heads={}
    for name,(x,ok) in bank.items():
        keep=train & ok & (y>0 if name=="pose" else y<2)
        target=(y[keep]==1).astype(float)
        if len(set(target))!=2:
            raise ValueError("Empty training class "+name)
        heads[name]=fit(x[keep],target,np.column_stack([y[keep],track[keep]]))
    return heads


def logits(heads,bank,which):
    return np.stack([np.where(ok[which],score(x[which],heads[k]).clip(-3,3),0.)
                     for k,(x,ok) in bank.items()])


def cross_fit(bank,y,track,train):
    res=np.zeros((3,len(y)))
    for tid in np.unique(track[train]):
        held=train&(track==tid)
        keep=train&(track!=tid)
        res[:,held]=logits(fit_heads(bank,y,track,keep),bank,held)
    heads=fit_heads(bank,y,track,train)
    res[:,~train]=logits(heads,bank,~train)
    return heads,res


def optimize(objective,initial):
    r=minimize(objective,initial,method="L-BFGS-B",options={"ftol":1e-12})
    if not r.success or not np.isfinite(r.x).all():
        raise ValueError(str(r.message))
    return r.x


def gate_features(geo_quality,lidar_quality,scans,visual,radar):
    return np.column_stack([np.ones(len(scans)),geo_quality,lidar_quality,
                 np.minimum(scans/12,1),abs(visual)/3,abs(radar)/3,visual*radar/9])


def fit_gate(x,base,radar,y,tracks,train):
    # The gate never sees held-out evaluation labels. Five seeds share each track's weight.
    use=train&(y<2)
    prior=np.where(base[:,use]==1,1.,-1.)
    target=y[use]
    w=balance(target,tracks[use])
    w=w[None,:]*(base[:,use]!=2)
    w/=w.sum()
    def loss(beta):
        z=prior+expit(x[use]@beta)*radar[use]
        return np.sum(w*(np.logaddexp(0,z)-z*target))+.015*(beta@beta)
    return optimize(loss,np.zeros(x.shape[1]))


def stack_inputs(base,post,visual,radar):
    # Contributions to Walking, Standing and Sitting respectively.
    identity=np.eye(3)[base.clip(0,2)]
    def broadcast(u):
        return np.broadcast_to(u,base.shape)
    def channel(w,s,c):
        return np.stack(list(map(broadcast,(w,s,c))),axis=-1)
    return np.stack([identity,channel(0,post/2,-post/2),channel(-visual/2,visual/2,0),
                     channel(-radar/2,radar/2,0)],axis=-1)


def fit_stack(design,y,tracks,train):
    w=balance(y[train],tracks[train])
    a=design[:,train]
    target=np.eye(3)[y[train]]
    # Shared nonnegative modality scales, shrink towards unit contributions.
    def loss(b):
        z=a@b
        ce=logsumexp(z,axis=2)-(target*z).sum(2)
        return (ce.mean(0)@w)+.025*np.sum((b-1)**2)
    result=minimize(loss,np.ones(4),bounds=[(0,4)]*4,method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return result.x


def decide(base,post,visual,radar,coef):
    prior=np.where(base==1,1.,-1.)
    geo=np.where(base>0,np.where(prior+post>0,1,2),base)
    margin=np.where(geo==1,1.,-1.)+radar
    fixed=np.where((geo==1)|(geo==0),(margin>0).astype(int),geo)
    scores=stack_inputs(base,post,visual,radar)@coef
    multi=scores.argmax(-1)
    multi=np.where((base<0)|((post==0)&(visual==0)&(radar==0)),base,multi)
    return geo,fixed,multi
