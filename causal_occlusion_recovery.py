"""Conservative causal re-linking and missing-mask temporal windows.

No annotations, future frames or synthetic pose coordinates enter these
operations. Track output only relabels observed boxes, never creates boxes.
Short-gap box extrapolation is used only inside the action feature tensor.
"""
from collections import defaultdict,deque,Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from webots_pose_association import compute_iou


def center(b): return (b[:2]+b[2:])/2


def predicted_box(history,frame):
    prev=np.array(history[-1][1],dtype=float); obs=list(history)[-5:]
    if len(obs)<2: return prev
    vel=np.median([(center(b)-center(a))/(j-i) for (i,a),(j,b) in zip(obs,obs[1:]) if j>i],axis=0)
    # Limit per-frame displacement to avoid explosive predictions after an
    # erroneous detection or fast size change.
    bounds=np.maximum((prev[2:]-prev[:2])*.15,3.)
    shift=np.clip(vel,-bounds,bounds)*(frame-obs[-1][0]); return prev+np.r_[shift,shift]


def stitch_tracks(records,max_gap=8,min_iou=.20,max_center=.35,margin=.10):
    """Link only newly appearing track IDs to inactive confirmed histories."""
    frames=defaultdict(list)
    for f,tid,*b in records: frames[f].append((tid,np.array(b,dtype=float)))
    if max_gap==0: return list(records),[(f,tid,tid) for f,tid,*_ in records],{'links':0,'conflicts':0,'ambiguous_pairs':0}
    mapping={}; hist=defaultdict(lambda:deque(maxlen=8)); next_id=0; output=[]; pairs=[]; stats=Counter()
    def fresh():
        nonlocal next_id
        v=next_id; next_id+=1; return v
    for frame,track in sorted(frames.items()):
        active={}; pending=[]
        # If a previously linked raw ID reappears simultaneously, do not
        # collapse two people. Preserve the better motion-consistent match.
        known=defaultdict(list)
        for raw,b in track:
            if raw in mapping: known[mapping[raw]].append((raw,b))
            else: pending.append((raw,b))
        for cid,items in known.items():
            if len(items)>1:
                pred=predicted_box(hist[cid],frame); items.sort(key=lambda x:compute_iou(x[1],pred),reverse=True)
                for raw,b in items[1:]:
                    new=fresh(); mapping[raw]=new; active[new]=(raw,b); stats['conflicts']+=1
            active[cid]=items[0]
        available=[cid for cid,h in hist.items() if cid not in active and len(h)>=3 and 0<=frame-h[-1][0]-1<=max_gap]
        sim=np.full((len(available),len(pending)),-np.inf)
        for i,cid in enumerate(available):
            old=predicted_box(hist[cid],frame); size=old[2:]-old[:2]
            for j,(raw,b) in enumerate(pending):
                ratio=(b[2:]-b[:2])/np.maximum(size,1); dist=np.linalg.norm(center(b)-center(old))/max(np.linalg.norm(size),1)
                iou=compute_iou(old,b)
                if iou>=min_iou and dist<=max_center and np.all((ratio>=.5)&(ratio<=2.)): sim[i,j]=iou-.25*dist
        feasible=np.isfinite(sim); accept=feasible.copy()
        # Reject competing rows/columns with near-equal evidence instead of
        # forcing a risky identity merge.
        for i,j in zip(*np.where(feasible)):
            row=np.delete(sim[i],j); col=np.delete(sim[:,j],i)
            if (len(row) and sim[i,j]-np.max(row)<margin) or (len(col) and sim[i,j]-np.max(col)<margin): accept[i,j]=False; stats['ambiguous_pairs']+=1
        rr,cc=linear_sum_assignment(np.where(accept,sim,-1e6),maximize=True)
        linked=set()
        for i,j in zip(rr,cc):
            if not accept[i,j]: continue
            cid=available[i]; raw,b=pending[j]; mapping[raw]=cid; active[cid]=(raw,b); linked.add(j); stats['links']+=1
        for j,(raw,b) in enumerate(pending):
            if j not in linked:
                cid=fresh(); mapping[raw]=cid; active[cid]=(raw,b)
        for cid,(raw,b) in sorted(active.items()):
            hist[cid].append((frame,b.copy())); pairs.append((frame,raw,cid)); output.append((frame,cid,*map(int,b)))
    if len(output)!=len(records) or len({(f,t) for f,t,*_ in output})!=len(output): raise RuntimeError('Stitch altered observation count or created duplicate IDs')
    return output,pairs,{k:stats[k] for k in ('links','conflicts','ambiguous_pairs')}


def normalize_pose(box,record,mode):
    d=record[mode]; kp=np.asarray(d['keypoints'],dtype=float); sc=np.asarray(d['scores'],dtype=float)
    valid=(sc>=.3)&np.isfinite(kp).all(axis=1); x=np.zeros((17,4),dtype=np.float32); cx,cy=center(box); h=max(box[3]-box[1],1.)
    x[valid,:2]=(kp[valid]-np.array([cx,cy]))/h; x[valid,2]=sc[valid]; x[valid,3]=1.
    return x


def make_window(boxes,joints,end,gap_max=0,max_missing=0,min_pose_frames=24,width=1280,height=720):
    ids=list(range(end-31,end+1))
    if ids[0] not in boxes or end not in boxes: return None,'insufficient_contiguous_track_history'
    observed=[f in boxes for f in ids]; missing=32-sum(observed); run=longest=0
    for ok in observed:
        run=0 if ok else run+1; longest=max(longest,run)
    if longest>gap_max or missing>max_missing: return None,'insufficient_contiguous_track_history'
    bx=[]; sk=[]; past=[]
    for f in ids:
        if f in boxes:
            b=np.array(boxes[f],dtype=float); past.append((f,b)); x=joints[f]
        else:
            # Only previously observed boxes form the causal predicted motion.
            b=predicted_box(past,f); b[::2]=np.clip(b[::2],0,width); b[1::2]=np.clip(b[1::2],0,height)
            if np.any(b[2:]<=b[:2]): b=past[-1][1].copy()
            x=np.zeros((17,4),dtype=np.float32)
        bx.append(b); sk.append(x)
    sk=np.stack(sk)
    if int((sk[:,:,3].sum(axis=1)>=6).sum())<min_pose_frames: return None,'insufficient_pose_coverage'
    b=np.array(bx,dtype=np.float32); cx=(b[:,0]+b[:,2])/2; cy=(b[:,1]+b[:,3])/2
    motion=np.stack([np.diff(cx,prepend=cx[0])/width,np.diff(cy,prepend=cy[0])/height,(b[:,2]-b[:,0])/width,(b[:,3]-b[:,1])/height],axis=1).astype(np.float32)
    return (sk,motion,missing),None
