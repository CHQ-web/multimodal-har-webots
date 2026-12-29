"""Matched native observations for the Semantic2D RTMO perturbation study."""
import numpy as np

JOINTS = ("nose","left_eye","right_eye","left_ear","right_ear",
          "left_shoulder","right_shoulder","left_elbow","right_elbow",
          "left_wrist","right_wrist","left_hip","right_hip",
          "left_knee","right_knee","left_ankle","right_ankle")


def native(z):
    # Sample a repeated camera exposure once per person, including across window boundaries.
    seen = set()
    use = np.zeros_like(z["frame"],bool)
    for i,f in enumerate(z["frame"]):
        for j,frame in enumerate(f):
            key = (z["scene"][i], z["track_id"][i], int(frame))
            if key not in seen:
                use[i,j] = True
                seen.add(key)
    return use


def jitter(x, z, common):
    """Box-height-normalized interpolation residual on shared consecutive triples."""
    residual = np.full(x.shape[:-1],np.nan)
    for i,f in enumerate(z["frame"]):
        _,idx = np.unique(f,return_index=True)
        a,b,c = idx[:-2],idx[1:-1],idx[2:]
        ts = z["rgb_ns"][i]
        dur = ts[c]-ts[a]
        if np.any(np.diff(ts[idx]) <= 0):
            raise ValueError("Clock order")
        keep = (dur < 180000000)&(f[c]-f[a]==2)
        valid = common[i,a]&common[i,b]&common[i,c]&keep[:,None]
        w = ((ts[b]-ts[a])/dur)[:,None,None]
        xy = x[i,:,:,:2]
        e = np.linalg.norm(xy[b]-((1-w)*xy[a]+w*xy[c]),axis=-1)
        residual[i,b] = np.where(valid,100*e,np.nan)
    return residual


def pose_metrics(x, full, crop, use, residual):
    vis = x[use][:,:,3] > .5
    conf = x[use][:,:,2]
    overall = full[use].sum(1)>=6
    ok = vis.sum(1)>=6
    if not np.array_equal(ok & ~overall,crop[use]) or (overall&~ok).any():
        raise ValueError("Recovery invariant")
    err = residual[use]
    valid = np.isfinite(err)
    return dict(person_frames=int(use.sum()), full_pose=overall.mean(), pose=ok.mean(),
                missing_pose=(~ok).mean(), recovered=int(crop[use].sum()),
                joint=vis.mean(), missing_joint=1-vis.mean(),
                knee=vis[:,13:15].mean(), ankle=vis[:,15:17].mean(),
                both_ankles=vis[:,15:17].all(1).mean(),
                confidence_zero=conf.mean(),
                confidence_visible=conf[vis].mean() if vis.any() else None,
                triples=int(valid.sum()), jitter_pct=np.median(err[valid]) if valid.any() else None)


def joint_metrics(x, baseline, use):
    v = x[use]
    mask = v[:,:,3] > .5
    before = baseline[use][:,:,3] > .5
    for j,name in enumerate(JOINTS):
        keep = mask[:,j]
        yield dict(joint=name, observed=int(keep.sum()), total=len(keep), coverage=keep.mean(),
                   lost=int((before[:,j]&~keep).sum()), gained=int((~before[:,j]&keep).sum()),
                   confidence_zero=v[:,j,2].mean(),
                   confidence_visible=v[keep,j,2].mean() if keep.any() else None)
