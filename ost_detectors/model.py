"""Matched person-box evaluation and fixed ByteTrack replay on cached detector outputs."""
import numpy as np


def ious(a,b):
    lo = np.maximum(a[:,None,:2], b[None,:,:2])
    hi = np.minimum(a[:,None,2:4], b[None,:,2:4])
    overlap = np.maximum(hi-lo,0).prod(2)
    area = lambda x: (x[:,2:4]-x[:,:2]).prod(1)
    return overlap / np.maximum(1e-9,area(a)[:,None]+area(b)[None,:]-overlap)


def match(boxes,gt):
    """Descending-score greedy matching. Ignore only unmatched non-duplicate distractor hits."""
    boxes = boxes[np.argsort(-boxes[:,4],kind="stable")]
    valid = gt[:,4]==1
    target = gt[valid]
    overlaps = ious(boxes,target)
    ignored = (ious(boxes,gt[~valid])>=.5).any(1)
    scores = np.full(len(target),-1.)
    fp = []
    for i,s in enumerate(boxes[:,4]):
        row = overlaps[i]
        if (row>=.5).any():
            free = np.where(scores<0,row,-1)
            j = free.argmax()
            if free[j]>=.5:
                scores[j] = s
                continue
        elif ignored[i]:
            continue
        fp.append(s)
    return np.column_stack((scores,target[:,3]-target[:,1],target[:,5])),np.asarray(fp)


def metrics(hits, errors, threshold):
    keep = hits[:,0]>=threshold
    tp = int(keep.sum())
    fp = int((errors>=threshold).sum())
    result = dict(gt=len(hits),tp=tp,fp=fp,fn=len(hits)-tp,precision=tp/max(1,tp+fp),
                  recall=tp/len(hits),f1=2*tp/(len(hits)+tp+fp))
    for label,sub in [("small",hits[:,1]<100),("lowvis",hits[:,2]<.5)]:
        result[label+"_gt"] = int(sub.sum())
        result[label+"_recall"] = float(keep[sub].mean()) if sub.any() else None
    return result


def sequence(dets,truth,fps):
    import supervision as sv
    from trackers import ByteTrackTracker
    tracker = ByteTrackTracker(high_conf_det_threshold=.5,track_activation_threshold=.6,
                               lost_track_buffer=30,minimum_consecutive_frames=1,frame_rate=fps)
    results = [[],[],[],[]]
    for b,gt in zip(dets,truth,strict=True):
        h,f = match(b,gt)
        objects = sv.Detections(xyxy=b[:,:4].astype(np.float32),
                                confidence=b[:,4].astype(np.float32),class_id=np.ones(len(b),dtype=int))
        tr = tracker.update(objects)
        ok = tr.tracker_id>=0
        active = np.column_stack((tr.xyxy[ok],tr.confidence[ok]))
        th,tf = match(active,gt)
        for dest,val in zip(results,(h,f,th,tf)):
            dest.append(val)
    return [np.concatenate(r) for r in results]
