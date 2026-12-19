"""Offline UP-Fall camera-specific selection. No action labels or subject IDs as inputs."""
import numpy as np


def select(ft, b, camera, n):
    """Return input row and segment per frame. Abstain on competing supported tracks."""
    if camera not in ("Camera1","Camera2"):
        raise ValueError("Unknown camera")
    selected = np.full(n,-1,np.int32)
    segment = np.full(n,-1,np.int32)
    x = (b[:,0]+b[:,2]) / 448.
    y = b[:,3]/224.
    h = (b[:,3]-b[:,1])/224.
    if camera=="Camera1":
        area = (y>=.70)&(h>=.35)
        anchor = area & (x>=.12)&(x<=.88)&(y>=.76)
    else:
        # The seated observer and desk occupy the right edge in Camera2.
        area = (x<.86)&(y>=.48)&(h>=.30)
        anchor = area & (x<.68)&(y>=.67)&(h>=.35)
    keep = np.zeros(len(b),bool)
    part = np.full(len(b),-1,np.int32)
    serial = 0
    for tid in np.unique(ft[area,1]):
        ids = np.flatnonzero(area & (ft[:,1]==tid))
        gap = np.diff(ft[ids,0])
        change = ((gap>4)|(np.abs(np.diff(x[ids]))>.20)|(np.abs(np.diff(y[ids]))>.22)
                  |(np.abs(np.diff(h[ids]))>.29))
        for sub in np.split(ids,1+np.flatnonzero(change)):
            core = ft[sub[anchor[sub]],0]
            if len(core)<8:
                continue
            # Limit support from a track that has moved away from the subject zone.
            frames = ft[sub,0]
            near = (np.searchsorted(core,frames+48,side="right")>np.searchsorted(core,frames-48))
            keep[sub[near]]=True
            part[sub[near]]=serial
            serial+=1
    counts = np.bincount(ft[keep,0],minlength=n)
    rows = np.flatnonzero(keep & (counts[ft[:,0]]==1))
    selected[ft[rows,0]]=rows
    segment[ft[rows,0]]=part[rows]
    return selected,segment,counts>1


def windows(segment,good,ambiguous,jump,stride):
    """Native-index continuity screen. Ordered, mutually exclusive rejection reasons."""
    def blocks(a):
        return np.lib.stride_tricks.sliding_window_view(a,32)[::stride]
    present=blocks(good)
    s=blocks(segment)
    mixed=(s.max(1)!=np.where(s<0,2**31-1,s).min(1)) & (s.max(1)>=0)
    gap=np.lib.stride_tricks.sliding_window_view(~present,4,axis=1).all(2).any(1)
    return np.select([blocks(ambiguous).any(1),mixed,blocks(jump)[:,1:].any(1),
                      ~present[:,0]|~present[:,-1],present.sum(1)<26,gap],
                     [1,2,3,4,5,6],default=0).astype(np.uint8)


def evaluate_clip(data,camera,n,stride):
    ft,b,k,s = (data[key] for key in ("ft","box","xy","scores"))
    idx,seg,amb = select(ft,b,camera,n)
    active = idx>=0
    ids = idx[active]
    tid=np.full(n,-1,np.int32)
    boxes=np.zeros((n,4),np.float32)
    xy=np.zeros((n,17,2),np.float32)
    scores=np.zeros((n,17),np.float32)
    boxes[active],xy[active],scores[active],tid[active]=b[ids],k[ids],s[ids],ft[ids,1]
    visible=scores>=.30
    pad=(boxes[:,2:]-boxes[:,:2])*.10
    inside=((xy>=0)&(xy<224)).all(2)
    aligned=((xy>=(boxes[:,:2]-pad)[:,None])&(xy<=(boxes[:,2:]+pad)[:,None])).all(2)
    mask=visible&inside&aligned
    good=mask.sum(1)>=6
    shared=mask[:-1]&mask[1:]
    height=np.maximum(1.,boxes[:,3]-boxes[:,1])
    dist=np.linalg.norm(xy[1:]-xy[:-1],axis=2)/np.maximum(height[1:],height[:-1])[:,None]
    jump=np.r_[False,good[1:]&good[:-1]&(seg[1:]==seg[:-1])&(shared.sum(1)>=4)&
               (2*((dist>.30)&shared).sum(1)>shared.sum(1))]
    reasons=windows(seg,good,amb,jump,stride)
    any_pose=np.bincount(ft[(s>=.30).sum(1)>=6,0],minlength=n)
    num_tracks=np.bincount(ft[:,0],minlength=n)
    stats=dict(frames=n,track_rows=len(ft),multi_track_frames=int((num_tracks>1).sum()),
               any_pose=int((any_pose>0).sum()),multi_pose=int((any_pose>1).sum()),
               no_tracks=int((num_tracks==0).sum()),ambiguous=int(amb.sum()),
               unsupported=int(((num_tracks>0)&~amb&~active).sum()),
               selected=int(active.sum()),discarded_rows=int(len(ft)-active.sum()),
               target_before_qc=int((visible.sum(1)>=6).sum()),target_good=int(good.sum()),
               excluded_joints=int((visible&~mask).sum()),valid_joints=int(mask[good].sum()),
               jumps=int(jump.sum()),segments=len(np.unique(seg[active])),
               candidates=len(reasons),accepted=int((reasons==0).sum()))
    for j,reason in enumerate(["ambiguous","mixed_segment","jump","endpoint","coverage","gap"],1):
        stats["reject_"+reason]=int((reasons==j).sum())
    for j in range(17):
        stats[f"miss_{j}"]=int((good&~mask[:,j]).sum())
    return stats,dict(track_id=tid,segment=seg,box=boxes,xy=np.where(mask[:,:,None],xy,0.),
                      scores=np.where(mask,scores,0.),mask=mask,good=good,ambiguous=amb,jump=jump,
                      window_code=reasons,window_start=np.arange(len(reasons),dtype=np.int32)*stride)
