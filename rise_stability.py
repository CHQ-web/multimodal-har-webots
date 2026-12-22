"""Causal postprocessing of a single person's ordered predictions."""
import numpy as np
from rise_features import fit,score,describe


def phase_features(x,m):
    # Recent vertical motion and changes in leg extension help locate the end of a rise.
    a=describe(x,m)[1]
    extra=[]
    for left,right in ((5,11),(11,15),(12,16),(11,13),(12,14)):
        ok=(x[:,:,left,3]>.5)&(x[:,:,right,3]>.5)
        d=x[:,:,right,1]-x[:,:,left,1]
        for n in (4,12):
            mask=ok[:,-n:]
            count=mask.sum(1)
            extra.append(np.where(count>=n//2,(d[:,-n:]*mask).sum(1)/count.clip(1),np.nan))
    return np.column_stack([a,*extra])


def train_phase(x,m,getting_up):
    # Six verified pre-boundary endpoints and six target endpoints.
    ids=np.arange(32)[None,:]+np.r_[0:6,6:18:2][:,None]
    z=x[:,ids].reshape(-1,32,17,4)
    b=m[:,ids].reshape(-1,32,5)
    b[:,0,:2]=0
    y=np.tile(np.arange(12)<6,len(x))
    keep=np.column_stack([getting_up,np.ones_like(getting_up)]).flatten()
    groups=np.column_stack([y,np.repeat(np.arange(len(x)),12)])
    return dict(head=fit(phase_features(z,b)[keep],y[keep].astype(float),groups[keep]),
                positive=int(sum(keep & y)),negative=int(sum(keep & ~y)))


def run(n1,n2,signals,phase,mode):
    """One track, no clock, annotation, action boundary or future inputs."""
    latched=False
    support=opposition=0
    out=[]
    for weak,strong,(gate,expert,recent),getting in zip(n1,n2,signals,phase,strict=True):
        active=recent and gate>=np.log(1.5)
        vote=active and expert>=np.log(2) and strong==1
        walk=active and expert<=-np.log(2)
        if strong==2:
            latched=False
            support=opposition=0
            out.append(2)
            continue
        if mode=="N3":
            if not latched and vote and expert>=np.log(4):
                latched=True
            opposition=opposition+1 if not vote and strong==0 else 0
            if walk or opposition>=4:
                latched=False
            out.append(1 if latched else weak)
            continue
        # N4 requires two high-confidence or three moderate votes. Strong
        # counterevidence shortens the release time from six ticks to two.
        support=support+1 if vote else 0
        opposition=opposition+1 if strong==0 else 0
        transition=mode=="N5" and getting>=0
        if not latched and support>=(2 if expert>=np.log(4) else 3) and not transition:
            latched=True
        if opposition>=(2 if walk else 6):
            latched=False
        out.append(1 if latched else weak if vote else strong)
    return np.array(out,dtype=np.uint8)


def extend(pred,signals,z,b,phase_model,length,warm):
    phase=score(phase_features(z,b),phase_model["head"]).reshape(-1,length)
    diag=signals.T.reshape(-1,length,3)
    arms=list(pred)
    for mode in ("N3","N4","N5"):
        result=pred[2].copy().reshape(len(pred[2]),-1,length)
        for s in range(len(result)):
            for i,skip in enumerate(warm):
                ix=slice(i*length+skip,(i+1)*length)
                result[s,i,skip:]=run(pred[1,s,ix],pred[2,s,ix],diag[i,skip:],phase[i,skip:],mode)
        arms.append(result.reshape(len(result),-1))
    return np.stack(arms),phase
