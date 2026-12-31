"""Short causal protection on return of a sparse pose. No boundary or class labels."""
import numpy as np

ARMS=tuple(f"Y{i}" for i in range(6))
CORE=[5,6,11,12,13,14,15,16]


def motion(box,tid):
    centre=(box[:,:2]+box[:,2:])/2
    return np.column_stack([np.diff(centre,axis=0,prepend=centre[:1])/[1280,720],
                            (box[:,2:]-box[:,:2])/[1280,720],tid>=0])


def recoveries(x,m,tid,segment):
    """Each record describes a return, using only observations through that step."""
    valid=(x[...,3]>.5)&(x[...,2]>=.3)
    seen=(m[:,4]>.5)&(tid>=0)&(segment>=0)
    present=(valid.sum(1)>=6)&seen
    out=[]
    for i in np.flatnonzero(present[1:]&~present[:-1])+1:
        j=i-1
        while j>=0 and not present[j] and i-j<=16:
            j-=1
        if j<0 or not present[j] or not 2<=i-j-1<=16:
            continue
        sl=slice(j,i+1)
        if not (seen[sl].all() and (tid[sl]==tid[i]).all() and (segment[sl]==segment[i]).all()):
            continue
        common=valid[i,CORE]&valid[j,CORE]
        delta=np.linalg.norm(x[i,CORE,:2]-x[j,CORE,:2],axis=1)
        jump=float(np.median(delta[common])) if common.sum()>=4 else None
        conf=float(np.mean(np.where(valid[i,CORE],x[i,CORE,2],0)))
        out.append(dict(tick=int(i),gap=int(i-j-1),common=int(common.sum()),confidence=conf,
                        jump=jump,weak=conf<.60,shift=jump is None or jump>.07))
    return out


def moving(m,k):
    if k<4:
        return True
    delta=m[k-3:k+1,:2]*[1280,720]
    net=np.linalg.norm(delta.sum(0))
    height=max(40,m[k,3]*720)
    return net>=.06*height and net>=.60*np.linalg.norm(delta,axis=1).sum()


def replay(raw,x,m,tid,segment):
    """Input is [seeds,ticks]. Arm only on three raw Standing votes before return."""
    p=np.repeat(raw[None],len(ARMS),axis=0)
    cues=recoveries(x,m,tid,segment)
    for r in cues:
        i=r["tick"]
        q,g=r["weak"],r["shift"]
        arms=np.array([False,True,q,g,q or g,q or g])
        ready=(raw[:,i-3:i]==1).all(1)
        r.update(armed=int(ready.sum()),initial_walk=int((ready&(raw[:,i]==0)).sum()))
        # Release immediately on Sitting or abstention. No corrected vote feeds back.
        for k in range(i,min(i+2,raw.shape[1])):
            if tid[k]!=tid[i] or segment[k]!=segment[i] or m[k,4]<=.5:
                break
            ready &= (raw[:,k]==0)|(raw[:,k]==1)
            if k<4 or (tid[k-4:k]!=tid[i]).any() or (segment[k-4:k]!=segment[i]).any() or moving(m,k):
                arms[5]=False
            p[:,:,k][arms[:,None]&(ready&(raw[:,k]==0))[None,:]]=1
        for h,a in enumerate(ARMS):
            r[a]=int((p[h,:,i:i+2]!=raw[:,i:i+2]).sum())
    if np.any((p!=raw)&((raw!=0)|(p!=1))):
        raise AssertionError("Illegal edit")
    return p,cues
