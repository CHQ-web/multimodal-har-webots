"""Reference-assisted search only. RTMO confidence is not proof of visibility."""
import numpy as np
from splitter import leg_metrics
from model import overlap,grids,LIMIT
from collections import defaultdict

def measurements(row):
    xy=row[1:35].reshape(17,2)
    scores=row[35:]
    mask=(scores>=.3)&(xy>=0).all(1)&(xy<[640,360]).all(1)
    if sum(mask)<4: return
    lo=xy[mask].min(0)
    hi=xy[mask].max(0)
    h=max(1.,float(hi[1]-lo[1]))
    box=np.r_[lo-.07*h,hi+.07*h]
    hip,knee,ankle=xy[11:13],xy[13:15],xy[15:]
    thigh=hip-knee
    calf=ankle-knee
    # Front-facing thighs may be foreshortened, so use vertical drop as well as knee angle.
    cosang=(thigh*calf).sum(1)/np.maximum(1e-6,np.linalg.norm(thigh,axis=1)*np.linalg.norm(calf,axis=1))
    angle=np.degrees(np.arccos(np.clip(cosang,-1,1)))
    ratio=abs(thigh[:,1])/np.maximum(1,calf[:,1])
    torso=(hip[:,1]-xy[5:7,1]).mean()
    legs=mask[11:].all() and mask[5:7].all()
    bent=(ratio<=.55)|((angle<=130)&(ratio<.85))
    sitting=legs and torso>.16*h and calf[:,1].min()>.10*h and bent.all() and ratio.mean()<.60
    loose=any(mask[k] and mask[k+2] and mask[k+4] and calf[k-11,1]>.09*h and
              ratio[k-11]<.8 for k in [11,12])
    clear=legs and mask.sum()>=13 and h>=55 and lo.min()>3 and (hi<[636,356]).all()
    return dict(frame=int(row[0]),keypoints=xy,scores=scores,mask=mask,box=box,height=round(h,2),
                visible=int(mask.sum()),min_leg=round(float(scores[11:].min()),4),
                hip_drop=round(float(ratio.mean()),3),angle=round(float(angle.mean()),2),
                sitting=int(sitting),loose=int(loose),clear=int(clear))

def match(people,beams):
    # Reject beams that could belong to another observed leg.
    owners=np.zeros((len(people),len(beams)),bool)
    uv=beams[:,3:5]
    for i,p in enumerate(people):
        box=p['box']
        p['overlap']=round(overlap(box,[q['box'] for q in people if q is not p]),4)
        p['clear']*=int(p['overlap']<=.10)
        inside=((uv>=box[:2])&(uv<=box[2:])).all(1)
        p['in_box']=int(inside.sum())
        p['nearest_shank_px']=''
        for _,_,_,w in leg_metrics(uv,beams[:,5:7],p):
            owners[i]|=(w>0)&inside
        if inside.any():
            distances=[float(ds[inside].min()) for _,ds,_,_ in leg_metrics(uv,beams[:,5:7],p)]
            if distances: p['nearest_shank_px']=round(min(distances),2)
    for i,p in enumerate(people):
        selected=owners[i]&(owners.sum(0)==1)
        ids=beams[selected,1].astype(int)
        r=beams[selected,2]
        p['beams']=' '.join(map(str,ids))
        p['hits']=len(ids)
        p['echo']=int(np.any((np.diff(ids)==1)&(np.abs(np.diff(r))<=.14)))
        p['strict']=int(p['echo'] and p['clear'] and p['sitting'])
        p['gate_px']=round(.08*(p['box'][3]-p['box'][1])+3,2)

def distance(a,b):
    common=a['mask']&b['mask']
    if common.sum()<6: return 10.
    h=min(a['height'],b['height'])
    if max(a['height'],b['height'])>1.35*h: return 10.
    return float(np.median(np.linalg.norm(a['keypoints'][common]-b['keypoints'][common],axis=1))/h)

def tracks(poses,projection,code):
    t,j,source,age,beams=[projection[k] for k in ['t','scan','source','age_ns','beams']]
    frames=defaultdict(list)
    for ix,row in enumerate(poses):
        p=measurements(row)
        if p:
            p.update(code=code,row=ix)
            frames[p['frame']].append(p)
    out=defaultdict(list)
    prev=[]
    number=0
    for f,people in sorted(frames.items()):
        l,r=np.searchsorted(beams[:,0],[f,f+1])
        match(people,beams[l:r])
        if prev and (prev[0]['frame']!=f-1 or t[f]-prev[0]['ns']>150_000_000): prev=[]
        costs=np.array([[distance(a,b) for a in prev] for b in people])
        for i,p in enumerate(people):
            k=int(costs[i].argmin()) if prev else -1
            if (k>=0 and costs[i,k]<.18 and (costs[i]<costs[i,k]+.055).sum()==1 and
                (costs[:,k]<costs[i,k]+.055).sum()==1):
                track=prev[k]['track']
            else:
                number+=1
                track=number
            p.update(track=track,ns=int(t[f]),scan=int(j[f]),reference=int(source[f]),age_ms=round(age[f]/1e6,3))
            p['reason']=next((why for flag,why in [
                (not p['sitting'],'pose_not_sitting'),(not p['clear'],'visibility_or_overlap'),
                (j[f]<0,'unsynced'),(source[f]<0,'label_unknown'),(not p['in_box'],'no_person_in_box'),
                (not p['hits'],'geometry_or_shared'),(not p['echo'],'no_adjacent_pair')] if flag),'review')
            out[track].append(p)
        prev=people
    return out

def windows(seq):
    # Examine all possible starts, retain distinct non-overlapping clips in descending evidence order.
    t=np.array([p['ns'] for p in seq])
    possible=[]
    if sum(p['strict'] for p in seq)<6: return []
    for a in range(len(t)):
        for clock,ix,age in grids(t[a:]):
            rows=[seq[a+i] for i in ix]
            if age.max()>LIMIT or len(set(ix))<14 or not all(p['clear'] and p['sitting'] for p in rows): break
            hits=sum(p['strict'] for p in rows)
            scans=len({p['scan'] for p in rows if p['strict']})
            if hits>=16 and scans>=8:
                possible.append(dict(code=seq[0]['code'],track=seq[0]['track'],first=rows[0]['frame'],last=rows[-1]['frame'],
                              unique=len(set(ix)),support=hits,scans=scans,frames=' '.join(str(p['frame']) for p in rows)))
            break
    kept=[]
    for w in sorted(possible,key=lambda r:(-r['scans'],-r['support'],r['first'])):
        if all(w['last']<v['first'] or w['first']>v['last'] for v in kept): kept.append(w)
    return kept
