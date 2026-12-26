"""Two independent causal decisions: candidate selection and short-gap continuity."""
import numpy as np

ARMS=("P1","P2","P3","P4")


def affinity(a,b):
    lo=np.maximum(a[:2],b[:2])
    hi=np.minimum(a[2:],b[2:])
    inter=np.prod(np.maximum(hi-lo,0))
    area=np.prod(a[2:]-a[:2])
    other=np.prod(b[2:]-b[:2])
    iou=float(inter/max(area+other-inter,1))
    distance=float(np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)/max(a[3]-a[1],1))
    return iou,distance


def select(candidates,last,age):
    # Tuples are (ByteTrack id, box, normalized skeleton). No action labels.
    if len(candidates)<=1:
        return candidates[0] if candidates else None
    scored=[]
    for track,box,x in candidates:
        n=int((x[:,3]>.5).sum())
        quality=float(np.clip(x[:,2],0,1).mean())
        prior=0
        same=False
        if last is not None and age<=7:
            iou,dist=affinity(last[1],box)
            same=last[0]==track and dist<=.5 and iou>=.15
            prior=.4*iou+.35*same
        if n>=6 or (same and n>=3):
            scored.append((prior+quality,track,box,x))
    scored.sort(key=lambda s:-s[0])
    if not scored or scored[0][0]<.30 or (len(scored)>1 and scored[0][0]-scored[1][0]<.15):
        return None
    return scored[0][1:]


def allow_link(last,current,age):
    if last is None:
        return False
    if last[0]==current[0] and age==1:
        return True
    if age>7:
        return False
    iou,distance=affinity(last[1],current[1])
    # Stricter for a new tracker id. Both endpoints need genuine observations.
    seen=(last[2][:,3]>.5)&(current[2][:,3]>.5)
    if seen.sum()<6:
        return False
    shift=np.median(np.linalg.norm(last[2][seen,:2]-current[2][seen,:2],axis=1))
    if last[0]!=current[0]:
        return age<=3 and iou>=.65 and distance<=.12 and shift<.12
    return iou>=.30 and distance<=.35 and shift<.25


def route(d,multi,arm):
    if arm not in ARMS:
        raise ValueError(arm)
    choose=arm in ("P2","P4")
    bridge=arm in ("P3","P4")
    length=len(d["tick"])
    tid=np.full(length,-1,dtype=int)
    segment=tid.copy()
    x=np.zeros_like(d["x"])
    box=np.zeros_like(d["box"])
    last=None
    previous=-100
    group=-1
    links=[]
    for i,count in enumerate(d["count"]):
        if count==1:
            current=(d["tid"][i],d["box"][i],d["x"][i])
        elif count>1 and choose:
            current=select(multi[i],last,i-previous)
        else:
            current=None
        if current is None:
            continue
        tid[i],box[i],x[i]=current
        if previous+1!=i or last is None or current[0]!=last[0]:
            if bridge and allow_link(last,current,i-previous):
                segment[previous+1:i]=group
                links.append((previous,i,int(last[0]),int(current[0])))
            else:
                group+=1
        segment[i]=group
        previous=i
        last=current
    # A gap can only affect a later window. There is no retroactive prediction.
    return dict(x=x,box=box,tid=tid,segment=segment,links=links)


def windows(r):
    observed=r["tid"]>=0
    segment=r["segment"]
    box=r["box"]
    centers=(box[:,:2]+box[:,2:])/2
    b=np.column_stack([np.diff(centers,axis=0,prepend=centers[:1])/[1280,720],
                       (box[:,2:]-box[:,:2])/[1280,720],observed]).astype(np.float32)
    b[~observed]=0
    b[1:,0:2][~observed[:-1]]=0
    ix=np.lib.stride_tricks.sliding_window_view(np.arange(len(segment)),32)
    valid=(segment[ix[:,0]]==segment[ix[:,-1]])&observed[ix[:,-1]]&(observed[ix].sum(1)>=26)
    ix=ix[valid]
    m=b[ix]
    m[:,0,:2]=0
    return ix[:,-1],r["x"][ix],m
