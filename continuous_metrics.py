"""Score continuous output without treating unlabelled footage as negative examples."""
import numpy as np
from transition_metrics import confirm


def blocks(mask,segment):
    indices=np.flatnonzero(mask)
    if len(indices):
        cuts=(np.diff(indices)!=1)|(np.diff(segment[indices])!=0)
        yield from np.split(indices,np.flatnonzero(cuts)+1)


def truth(pts,intervals):
    y=np.full(len(pts),-1,dtype=int)
    seg=y.copy()
    for i,(a,b,label) in enumerate(intervals):
        ids=(pts>=a-1e-4)&(pts<b-1e-4)
        if np.any(y[ids]>=0):
            raise ValueError("Overlapping labels")
        y[ids]=label
        seg[ids]=i
    return y,seg


def metrics(p,y,seg,track):
    valid=(y>=0)&(p>=0)
    if not valid.any():
        raise ValueError("No scored frames")
    cm=np.bincount(y[valid]*3+p[valid],minlength=9).reshape(3,3)
    den=cm.sum(0)+cm.sum(1)
    macro=float(np.mean(2*cm.diagonal()/den)) if (cm.sum(1)>0).all() else None
    adjacent=valid[:-1]&valid[1:]&(seg[1:]==seg[:-1])&(track[1:]==track[:-1])
    changes=adjacent&(p[:-1]!=p[1:])
    wrong=valid&(p!=y)
    starts=np.cumsum(np.r_[True,~adjacent])
    lengths=[len(ix) for ix in blocks(wrong,starts)]
    # One sustained false action per contiguous run of a specific wrong class.
    alarms=[ix for ix in blocks(wrong,np.cumsum(np.r_[True,~adjacent|(p[1:]!=p[:-1])])) if len(ix)>=3]
    minutes=valid.sum()/1500
    return dict(annotated=int((y>=0).sum()),scored=int(valid.sum()),coverage=float(valid.sum()/(y>=0).sum()),
        accuracy=float(np.mean(p[valid]==y[valid])),macro_f1=macro,correct_share=float(cm.trace()/(y>=0).sum()),
        switches=int(changes.sum()),switches_min=float(changes.sum()/minutes),
        false_alarms=len(alarms),alarms_min=float(len(alarms)/minutes),error_runs=len(lengths),
        error_ms=float(np.mean(lengths)*40) if lengths else 0,longest_ms=max(lengths,default=0)*40,
        error_seconds=float(wrong.sum()/25),confusion=cm.tolist())


def boundaries(p,pts,track,events):
    for event in events:
        i=int(np.searchsorted(pts,event["start"]-1e-4))
        q=p[i:i+32]
        if len(q)!=32 or pts[i+31]>=event["stop"]-1e-4:
            raise ValueError("Event not fully covered by recording")
        target=event["new"]
        first=confirm(q,target,32)
        ok=bool(i>0 and (p[i-1:i+32]>=0).all() and np.all(track[i-1:i+32]==track[i]))
        yield dict(start=event["start"],old=event["old"],target=target,complete=int(ok),
            available=int((q>=0).sum()),prior=int(p[i-1]),first=int(q[0]),
            confirmed=int(first<32),delay_ms=40*first,walk_after=int(0 in q[first+1:]) if first<32 else None,
            trace="".join("-" if v<0 else str(v) for v in q))
