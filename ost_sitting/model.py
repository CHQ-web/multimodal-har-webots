"""Label-independent pose and range proposals. All coordinates in native pixels."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def inside(points,box):
    return ((points>=box[:2])&(points<=box[2:])).all(-1)


def recover(people,cache):
    boxes=np.array([p["box"] for p in people])
    poses=[]
    for p in people:
        xy=np.asarray(p["keypoints"],float)
        conf=np.where(p["mask"],p["scores"],0.)
        poses.append(np.column_stack([xy,conf]))
    flags=["unchanged"]*len(people)
    for i,p in enumerate(people):
        if (poses[i][:,2]>=.3).sum()>=6:
            continue
        record=cache.get(p["track_id"])
        if record is None:
            flags[i]="not_in_cache"
            continue
        flags[i]="no_prediction"
        b=boxes[i]
        candidates=[]
        for pts,s in zip(record["xy"],record["scores"]):
            xy=np.asarray(pts)
            conf=np.array(s)
            valid=conf>=.30
            keep=valid&inside(xy,b)
            flags[i]="support"
            if keep.sum()<6 or keep.sum()<.75*valid.sum() or keep[[5,6,11,12]].sum()<2:
                continue
            if (np.ptp(xy[keep,1])<.22*(b[3]-b[1]) or np.mean(conf[keep])<.45):
                continue
            flags[i]="competition"
            conflict=False
            for j,other in enumerate(poses):
                if i==j:
                    continue
                shared=keep&(other[:,2]>=.30)
                if inside(xy[keep],boxes[j]).mean()>.65:
                    conflict=True
                if shared.sum()>=4:
                    height=min(b[3]-b[1],boxes[j,3]-boxes[j,1])
                    delta=np.linalg.norm(xy[shared]-other[shared,:2],axis=1)
                    if np.median(delta)<=.10*height:
                        conflict=True
            if conflict:
                continue
            conf[~keep]=0
            candidates.append((conf.sum(),np.column_stack([xy,conf])))
        candidates.sort(key=lambda x:-x[0])
        if len(candidates)>1 and candidates[0][0]-candidates[1][0]<.75:
            flags[i]="ambiguous"
        elif candidates:
            flags[i]="context"
            poses[i]=candidates[0][1]
    return poses,flags


def shank_match(boxes,poses,clusters,dy,locked):
    """Reserve L5. Use projected shank and ankle geometry only for unassigned pairs."""
    n,m=len(boxes),len(clusters)
    result=[-1]*n
    if not n or not m:
        return result
    spot=clusters[:,6:8]+[0,dy]
    foot=clusters[:,8:10]+[0,dy]
    cost=np.full((n,m),100.,dtype=float)
    for i,(b,pose) in enumerate(zip(boxes,poses)):
        x,y,X,Y=b
        h=Y-y
        if h<32 or Y>=358:
            continue
        for knee,ankle in ((13,15),(14,16)):
            if min(pose[knee,2],pose[ankle,2])<.35:
                continue
            a=pose[ankle,:2]
            v=pose[knee,:2]-a
            if v[1]>-max(.06*h,3) or not inside(a,b):
                continue
            t=np.clip(((spot-a)@v)/(v@v),0,1)
            dist=np.linalg.norm(spot-(a+t[:,None]*v),axis=1)/(.08*h+3)
            dx=abs(foot[:,0]-a[0])/(.09*h+4)
            dyfoot=abs(foot[:,1]-(a[1]+.045*h))/(.12*h+5)
            ok=inside(spot,b)&(dist<=1)&(dx<=1)&(dyfoot<=1)
            cost[i]=np.minimum(cost[i],np.where(ok,.50*dist+.25*dx+.25*dyfoot,100))
    free=cost.copy()
    free[np.array(locked)>=0,:]=100
    free[:,np.isin(clusters[:,2],locked)]=100
    rows,cols=linear_sum_assignment(np.c_[free,np.full((n,n),.82)])
    for i,k in zip(rows,cols):
        if k>=m:
            continue
        rival=min(np.min(np.delete(cost[i],k),initial=.82),np.min(np.delete(cost[:,k],i),initial=.82))
        if rival-cost[i,k]>=.10:
            result[i]=k
    return result
