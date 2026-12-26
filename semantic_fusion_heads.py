"""Fixed late fusion on Walking / Standing. Fit on training tracks only."""
import numpy as np
from rise_features import fit,score

ARMS=("M1","M2","M3","M4","M5","M6")


def kinematics(times,xy,w):
    t=(times-times[0])/1e9
    w=w/w.sum()
    centered=t-w@t
    slope=(w*centered)@xy/max(1e-9,w@(centered**2))
    delta=xy-w@xy
    spread=np.sqrt(w@np.sum(delta**2,axis=1))
    drift=np.linalg.norm(xy[-1]-xy[0])/(t[-1]-t[0])
    residual=np.sqrt(w@np.sum((delta-centered[:,None]*slope)**2,axis=1))
    return np.log1p([np.linalg.norm(slope),spread,drift,residual])


def radar_features(stamp,xy,mask,weight,age,weighted):
    idx=np.flatnonzero(mask)
    _,first=np.unique(stamp[idx],return_index=True)
    idx=idx[first]
    if len(idx)<3 or stamp[idx[-1]]-stamp[idx[0]]<200_000_000:
        return np.zeros(4),0.,len(idx)
    w=weight[idx]*np.exp(-age[idx]/150) if weighted else np.ones(len(idx))
    gain=float(w.mean()*min(1,len(idx)/8)) if weighted else 1.
    return kinematics(stamp[idx],xy[idx],w),gain,len(idx)


def visual_features(d,i,take):
    ids=np.flatnonzero(take)
    _,first=np.unique(d["frame"][i,ids],return_index=True)
    ids=ids[first]
    if len(ids)<3:
        return np.zeros(4),0.,len(ids)
    box=d["boxes"][i,ids].astype(float)
    feet=np.column_stack([(box[:,0]+box[:,2])/2,box[:,3]])
    # Normalise by median box height. No future images.
    feet/=max(1,np.median(box[:,3]-box[:,1]))
    return kinematics(d["rgb_ns"][i,ids],feet,np.ones(len(ids))),1.,len(ids)


def evidence(d,accepted,world,stamp,good,covered):
    scores={}
    heads={}
    counts={}
    for name,q,weighted in (("visual",None,False),("L8",0,False),("L8w",0,True),("L11w",1,True)):
        parts=[]
        for i,take in enumerate(accepted):
            if q is None:
                parts.append(visual_features(d,i,take))
            else:
                mask=take&good[i]&d["lidar_mask"][i,:,q]
                radar=d["lidar"][i,:,q]
                parts.append(radar_features(stamp[i],world[i,:,q],mask,radar[:,4],radar[:,3],weighted))
        x,gain,n=map(np.asarray,zip(*parts))
        ids=(d["split"]=="train")&covered&(gain>0)&(d["y"]<2)
        y=d["y"][ids]
        if set(y)!={0,1}:
            raise ValueError("Insufficient training support")
        head=fit(x[ids],y,np.column_stack([y,d["track_id"][ids]]))
        heads[name]=dict(head=head,walking=int(sum(y==0)),standing=int(sum(y==1)))
        scores[name]=gain*np.clip(score(x,head),-3,3)
        counts[name]=(gain,n)
    return scores,counts,heads


def fuse(base,scores):
    # One fixed unit for the visual decision. No intervention on abstentions or Sitting.
    prior=np.where(base==1,1.,-1.)
    vis=scores["visual"]
    offsets=[0,vis,scores["L8"],scores["L8w"],scores["L11w"],vis+scores["L11w"]]
    return np.stack([np.where((base==0)|(base==1),(prior+a>0).astype(int),base) for a in offsets])
