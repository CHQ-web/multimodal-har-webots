"""Q0–Q3. No action labels, point semantics or future-window data enter these features."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from semantic_fusion_heads import kinematics


def legs(people, clusters, widths, shift):
    """Assign at most one real, distinct surface to each observed shin."""
    result = {p["track_id"]: {} for p in people}
    if not len(clusters):
        return result
    uv = clusters[:,6:8]+[0,shift]
    foot = clusters[:,8:10]+[0,shift]
    rows, keys = [], []
    for p in people:
        x,y,u,v = p["box"]
        h = v-y
        if h<32 or v>=358:
            continue
        for k in (13,14):
            if not (p["mask"][k] and p["mask"][k+2]):
                continue
            a,b = np.asarray(p["keypoints"])[[k,k+2]]
            direction = b-a
            t = ((uv-a)@direction/max(direction@direction,1e-6)).clip(0,1)
            ds = np.linalg.norm(uv-a-t[:,None]*direction,axis=1)/(.08*h+3)
            da = np.linalg.norm(foot-b,axis=1)/(.14*h+5)
            keep = ((uv[:,0]>=x)&(uv[:,0]<=u)&(uv[:,1]>=y)&(uv[:,1]<=v)&
                    (widths>=.055)&(widths<=.24)&(ds<=1)&(da<=1))
            rows.append(np.where(keep,.5*(ds+da),100.))
            keys.append((p["track_id"],k))
    if not rows:
        return result
    cost = np.array(rows)
    rr,cc = linear_sum_assignment(np.c_[cost,np.ones((len(rows),len(rows)))])
    for i,j in zip(rr,cc):
        if j>=len(clusters):
            continue
        alt = min(np.delete(cost[:,j],i).min(initial=1.),np.delete(cost[i],j).min(initial=1.))
        if alt-cost[i,j]>=.05:
            tid,k = keys[i]
            result[tid][k] = int(j)
    return result


def supported(ts, n, seconds):
    return len(ts)>=n and ts[-1]-ts[0]>=round(seconds*1e9)


def pair_features(ts,pairs):
    # No assumption of correct left / right assignment across frames.
    a = np.asarray(pairs)
    center = a.mean(axis=1)
    sep = np.linalg.norm(a[:,0]-a[:,1],axis=1)
    times = np.asarray(ts)
    near = np.diff(times)<=160_000_000
    if not supported(ts,6,.50) or near.sum()<4:
        return None
    speed = np.abs(np.diff(sep)[near])/(np.diff(times)[near]/1e9)
    return np.r_[kinematics(times,center,np.ones(len(ts))),
                 np.median(sep),np.ptp(np.percentile(sep,[10,90])),np.median(speed)]


def history(ts, clouds, end):
    """A fixed 4 cm world grid of last hits. Never fill missing beams."""
    image = np.zeros((96,96),np.uint8)
    if not clouds:
        return image,0
    center = np.median(np.concatenate(clouds),axis=0)
    dropped = 0
    for stamp,cloud in zip(ts,clouds,strict=True):
        age = (int(end)-int(stamp))/1e9
        if age < 0:
            raise ValueError("Future scan")
        ij = np.floor((cloud-center)/.04+48).astype(int)
        good = ((ij>=0)&(ij<96)).all(1)
        dropped += int((~good).sum())
        x,y = ij[good].T
        image[y,x] = max(1,255-round(254*age/1.35))
    return image,dropped


def history_features(image):
    y,x = np.nonzero(image)
    xy = np.stack([x,y],axis=1)*.04
    xy -= xy.mean(0)
    age = image[y,x].astype(float)/255
    age -= age.mean()
    cov = xy.T@xy/len(x)
    eig = np.sqrt(np.maximum(0,np.linalg.eigvalsh(cov)))
    direction = np.linalg.norm(age@xy)/max(np.linalg.norm(age)*np.linalg.norm(xy),1e-8)
    return np.r_[np.log1p(len(x)),eig,age.std(),direction]


def summarize(anchor, paired, single, end):
    out = {}
    if supported([a[0] for a in anchor],3,.2):
        for i,name in enumerate(("Q0","Q1"),1):
            out[name] = kinematics(np.asarray([a[0] for a in anchor]),
                                   np.stack([a[i] for a in anchor]),np.ones(len(anchor)))
    if paired:
        feat = pair_features(*zip(*paired))
        if feat is not None:
            out["Q2"] = feat
            out["midpoint"] = feat[:4]
            out["spacing"] = feat[4:]
    stamps = [a[0] for a in single]
    image,dropped = history(stamps,[a[1] for a in single],end)
    if supported(stamps,8,.65) and (image>0).sum()>=4 and not dropped:
        out["Q3"] = history_features(image)
        out["occupancy"] = out["Q3"][:3]
    return out,image,dropped
