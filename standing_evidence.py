"""Offline native-frame measurements and isolated changes to frozen model inputs."""
import cv2
import numpy as np
from walk_diagnostic import ego, continuity
from walk_review import render

ARMS = ("M10", "sway", "hip_sway", "joints", "boxes", "camera", "camera_boxes",
        "combined", "reverse", "fixed_motion", "camera_no_laser")


def residual(x, t):
    """Innovation relative to linear interpolation, measured in the input units."""
    e = np.full(len(t), np.nan)
    if len(t) < 3:
        return e
    f = ((t[1:-1]-t[:-2])/(t[2:]-t[:-2]))[:,None]
    delta = x[1:-1] - (x[:-2]*(1-f)+x[2:]*f)
    e[1:-1] = np.where((t[2:]-t[:-2]) < 180_000_000, np.linalg.norm(delta,axis=1), np.nan)
    return e


def median(x, n=1):
    v = np.asarray(x)
    return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).sum()>=n else None


def amplitude(x):
    return float(np.ptp(np.percentile(x,[10,90]))) if len(x)>=6 else None


def smooth(x, t, valid):
    # Symmetric, offline 1:2:1. Preserve endpoints, occlusion masks and clock gaps.
    a = x.copy()
    ok = valid[2:] & valid[1:-1] & valid[:-2]
    ok[(t[2:]-t[:-2])>=180_000_000] = False
    a[1:-1][ok] = ((x[:-2]+2*x[1:-1]+x[2:])*.25)[ok]
    return a


def offsets(x, times):
    """Low-frequency lateral torso displacement and hip-relative point noise."""
    seen = x[...,3]>.5
    hip = x[:,11:13,:2].mean(1)
    shoulder = x[:,5:7,:2].mean(1)
    trunk = shoulder-hip
    ok = seen[:,[5,6,11,12]].all(1)
    legs = seen[:,[11,12,15,16]].all(1)
    sway = np.zeros(len(times))
    if ok.sum()>=6:
        slow = smooth(smooth(trunk,times,ok),times,ok)
        sway[ok] = slow[ok,0]-np.median(slow[ok,0])
    # Changes common to all joints cancel in the hip-relative jitter intervention.
    good = seen & seen[:,11:13].all(1)[:,None]
    local = x[...,:2]-hip[:,None,:]
    joint_delta = smooth(local,times,good)-local
    err = np.full(len(times),np.nan)
    err[ok] = residual(trunk[ok], times[ok])*100
    hip_ankle = hip-x[:,15:17,:2].mean(1)
    return sway, joint_delta, err, dict(torso_frames=ok.sum(), leg_frames=legs.sum(),
        torso_jitter_pct=median(err,4), torso_sway_pct=amplitude(sway[ok]*100),
        hip_ankle_sway_pct=amplitude(100*hip_ankle[legs,0]))


def changes(arm, x, box, t, flow):
    if arm not in ARMS:
        raise ValueError(arm)
    a, b = x.copy(), box.copy()
    if arm in ("sway","joints","combined"):
        sway, delta, _, _ = offsets(x,t)
        if arm=="sway":
            a[:,:11,0] -= sway[:,None]*(x[:,:11,3]>.5)
        else:
            a[...,:2] += delta
    if arm=="hip_sway":
        ok = (x[:,[11,12,15,16],3]>.5).all(1)
        rel = x[:,11:13,0].mean(1)-x[:,15:17,0].mean(1)
        if ok.sum()>=6:
            slow = smooth(smooth(rel,t,ok),t,ok)
            delta = np.where(ok,slow-np.median(slow[ok]),0.)
            a[:,:13,0] -= delta[:,None]*(x[:,:13,3]>.5)
    if arm=="fixed_motion":
        # Extreme control: no translation/size cues. Keep normalized skeleton fixed.
        b[:] = np.median(b,axis=0)
    if arm=="reverse":
        b += np.tile(flow,(1,2))
    if arm in ("camera","camera_boxes","combined","camera_no_laser"):
        b -= np.tile(flow,(1,2))
    if arm in ("boxes","camera_boxes","combined"):
        # Preserve absolute joint locations in the possibly stabilized image.
        old = b.copy()
        b = smooth(b,t,np.ones(len(t),bool))
        c = (old[:,:2]+old[:,2:]-b[:,:2]-b[:,2:])/2
        xy = (a[...,:2]*(old[:,3]-old[:,1])[:,None,None]+c[:,None,:])/(b[:,3]-b[:,1])[:,None,None]
        a[...,:2] = np.where(a[...,3:]>.5,xy,0.)
    return a,b


def pair_flow(left,right,people_a,people_b,point):
    """Match background outside all tracked boxes, keeping local forward-backward inliers."""
    def mask(im, people):
        m = np.full(im.shape,255,np.uint8)
        for p in people:
            x,y,X,Y = np.rint(p['box']).astype(int)
            cv2.rectangle(m,(x-6,y-6),(X+6,Y+6),0,-1)
        return m
    u = cv2.goodFeaturesToTrack(left,400,.008,6,mask=mask(left,people_a))
    if u is None:
        return np.zeros(2),0
    v,ok,_ = cv2.calcOpticalFlowPyrLK(left,right,u,None)
    back,rev,_ = cv2.calcOpticalFlowPyrLK(right,left,v,None)
    x,y = np.rint(v[:,0]).astype(int).T
    keep = ((ok & rev)[:,0]>0) & (np.linalg.norm((back-u)[:,0],axis=1)<1.)
    keep &= (x>=0)&(y>=0)&(x<right.shape[1])&(y<right.shape[0])
    keep[keep] &= mask(right,people_b)[y[keep],x[keep]]>0
    ix = np.flatnonzero(keep)
    if len(ix)<8:
        return np.zeros(2),0
    ids = ix[np.argsort(np.linalg.norm(u[ix,0]-point,axis=1))[:30]]
    return np.median((v-u)[ids,0],axis=0), len(ids)


def describe(x, box, t, frames, tid, people, od, flow, support, conf):
    sway, _, err, stats = offsets(x,t)
    h = box[:,3]-box[:,1]
    feet = np.column_stack((box[:,[0,2]].mean(1), box[:,3]))
    box_err = residual(feet,t)/np.median(h)*100
    bg = flow[-1]-flow[0]
    delta = feet[-1]-feet[0]
    stats.update(**ego(od,t),**continuity(box,x,frames,t,tid,people),
                 dual_ankles=int((x[:,15:17,3]>.5).all(1).sum()),
                 conf_min=min(conf), h_min=h.min(), h_max=h.max(),
                 max_height_step=np.max(abs(np.diff(h))),
                 box_jitter_pct=median(box_err,4), flow_pairs=int(sum(support[1:]>0)),
                 foot_net_px=np.linalg.norm(delta), bg_net_px=np.linalg.norm(bg),
                 relative_net_px=np.linalg.norm(delta-bg),
                 box_after_pct=median(residual(feet-flow,t)*100/np.median(h),4))
    return stats,err,box_err,sway


def contact(out,name,ids,images,box,people,tid):
    card = render(out,name,ids,images,box,people,tid,[None]*len(ids))
    # Original image coordinates, fixed field of view. Keep motion visible across frames.
    tiles = []
    for f, im, b in zip(ids,images,box):
        v = im.copy()
        x,y,X,Y = np.rint(b).astype(int)
        cv2.rectangle(v,(x,y),(X,Y),(255,255,0),2)
        tile = cv2.resize(v,(320,180))
        cv2.putText(tile,str(f),(5,19),0,.5,(0,240,255),1,16)
        tiles.append(tile)
    while len(tiles)%4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])
    if not cv2.imwrite(str(out/(name+"_full.jpg")),sheet):
        raise ValueError("Sheet")
    return card
