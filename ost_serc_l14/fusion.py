"""No point labels or candidate outcomes in these four prediction paths."""
import numpy as np
from scipy.spatial.transform import Rotation
import cv2
from semantic2d_calibration import transform_to_root,jump_ends,edge_distance,inside
from geometry import project,HEIGHT
from splitter import leg_metrics
from background import Background
from temporal import History,accumulate

GROUPS=('L14-A','L14-B','L14-C','L14-D')

def project_xy(g,xy,bias):
    xyz=np.c_[xy,np.zeros(len(xy))]
    return project(xyz,*g.params)+bias,project(xyz-[0,0,HEIGHT],*g.params)+bias

def fit_offset(g,raw,j0,images,archive,shift):
    # Disjoint earlier SERC intervals. Equal frame weights. No reference labels or HAR scores.
    cv2.setNumThreads(1)
    dx=np.arange(-8,9)
    blocks=[]
    with archive.open('rb') as stream:
        for start,end in [(0,420),(420,540)]:
            data=[]
            for f in range(start,end,3):
                j=j0[f]
                if j<0: continue
                r=raw[j].astype(float)
                valid=np.isfinite(r)&(r>.1)&(r<60)
                b=np.flatnonzero(jump_ends(np.where(valid,r,0),valid))
                uv,_=project_xy(g,g.cs[b]*r[b,None],[0,shift])
                px=np.rint(uv[inside(uv,640,360,12)]).astype(int)
                if len(px)<3: continue
                off,size=images[f,2:]
                stream.seek(off)
                image=cv2.imdecode(np.frombuffer(stream.read(size),np.uint8),1)
                dist=edge_distance(image)
                err=dist[px[:,1,None],px[:,0,None]+dx]
                data.append(err)
            if len(data)<10: raise ValueError('Sparse calibration data')
            blocks.append(data)
    def evaluate(block):
        scores=np.mean([np.minimum(q,12.).mean(0) for q in block],axis=0)
        errors=np.vstack(block)
        return [dict(dx=int(v),frames=len(block),points=len(errors),loss=float(scores[i]),
                median_px=float(np.median(errors[:,i])),within_5=float((errors[:,i]<=5).mean()))
                for i,v in enumerate(dx)]
    fit,test=map(evaluate,blocks)
    best=min(fit,key=lambda p:(p['loss'],abs(p['dx'])))['dx']
    return best,[dict(split=s,**v) for s,block in [('fit',fit),('holdout',test)] for v in block]

def setup(meta,od,raw,st,sa,g):
    tf=[dict(parent=q[0],child=q[1],xyz=q[2:5],xyzw=q[5:]) for q in meta['tf']]
    T,names=transform_to_root(tf,meta['scan']['frame'])
    if names[-1]!='base_link': raise ValueError(names)
    clocks,pose=od['clocks'],od['poses']
    ot,oa=clocks.T
    valid=np.isfinite(raw)&(raw>=.5)&(raw<=12)
    bg=Background(raw,valid,st,sa,g.cs,T,ot,pose)
    def at(t,a):
        ii=np.minimum(np.searchsorted(ot,t,side='right'),np.searchsorted(oa,a,side='right'))-1
        ok=(ii>=0)&(t-ot[ii]<=50_000_000)
        world=Rotation.from_quat(pose[ii,3:7]).as_matrix()
        return ok,(world@T[:3,:3])[:,:2,:2],pose[ii,:2]+world[:,:2,:]@T[:3,3]
    bg.ok,bg.rot,bg.offset=at(st,sa)
    return bg,History(bg),at

def scores(uv,foot,p):
    x,y,X,Y=p['box']
    good=inside(uv,640,360)&((uv>=[x,y])&(uv<=[X,Y])).all(1)
    legs=leg_metrics(uv,foot,p)
    w=np.maximum.reduce([v[3] for v in legs]) if legs else np.full(len(uv),-1.)
    return np.where(good&(w>0),w,0.)

def rank(g,xy,bias,people,row):
    uv,foot=project_xy(g,xy,bias)
    w=scores(uv,foot,people[row])
    for other,q in people.items():
        if other!=row: w[scores(uv,foot,q)>0]=0
    return w

def span(bg,j,k):
    r=bg.raw[j]
    lo,hi=k,k+1
    while lo>0 and bg.valid[j,lo-1] and abs(r[lo]-r[lo-1])<=.10: lo-=1
    while hi+1<len(r) and bg.valid[j,hi+1] and abs(r[hi]-r[hi+1])<=.10: hi+=1
    return float(np.linalg.norm(bg.xy(j,np.array([lo]))[0]-bg.xy(j,np.array([hi]))[0]))

def infer(g,shift,dx,bg,history,at,j,t,a,people,row):
    ids=np.flatnonzero(bg.valid[j])
    current=bg.xy(j,ids)
    old=rank(g,current,[0,shift],people,row)
    fixed=rank(g,current,[dx,shift],people,row)
    ok,R,O=at(np.array([t]),np.array([a]))
    valid=bool(ok[0] and bg.ok[j])
    # History.collect compensates the nine previous scans to the current laser frame.
    xy,ix,age=history.collect(j,ids,True)
    counts,support,center=accumulate(xy,ix,age,10)
    projected=(center@bg.rot[j].T+bg.offset[j]-O[0])@R[0]
    temporal=rank(g,projected,[dx,shift],people,row) if valid else np.zeros(len(ids))
    move=float(np.linalg.norm(bg.offset[j]-O[0])) if valid else None
    z=bg.raw[j,ids]
    starts=np.flatnonzero((np.diff(ids)==1)&(abs(np.diff(z))<=.14))
    records=[]
    for i in starts:
        q=slice(i,i+2)
        u,v,w=[float(x[q].min()) for x in (old,fixed,temporal)]
        if max(u,v,w)<=0: continue
        k=int(ids[i])
        seen=int(counts[q].min())
        mass=float(support[q].mean())
        width=span(bg,j,k)
        hits,total=bg.votes(j,current[q])
        persistence=(hits+.5*(3-total))/3
        shape=np.exp(-.5*((width-.135)/.085)**2)
        # Same-side keypoint confidence is part of the geometry term w.
        trust=.45*w+.30*mass+.25*shape-.18*persistence
        c=w>0 and seen>=3
        gates=[u>0,v>0,c,c and .035<=width<=.32 and trust>=.48]
        records.append(dict(beam=k,n_scans=seen,history=round(mass,5),width_m=round(width,4),
                     static_hits=hits,lags=total,pose_A=round(u,5),pose_B=round(v,5),pose_C=round(w,5),
                     fusion=round(float(trust),5),**dict(zip(GROUPS,map(int,gates)))))
    detail=[]
    for i in np.flatnonzero((ids>=360)&(ids<=380)):
        detail.append(dict(beam=int(ids[i]),range_m=float(z[i]),support=int(counts[i]),
                      history_indices=' '.join(map(str,ix[i])),pose_A=float(old[i]),
                      pose_B=float(fixed[i]),pose_C=float(temporal[i])))
    return records,valid,move,detail

def nearest_pairs(bg,j,starts):
    # Offline only. Choose the closest consecutive pair without access to labels.
    h=j+1
    if not (bg.ok[j] and bg.ok[h]): raise ValueError('invalid diagnostic odometry')
    b=np.flatnonzero(bg.valid[h])
    xyz=bg.xy(h,b)@bg.rot[h].T+bg.offset[h]
    ii=np.flatnonzero((np.diff(b)==1)&(abs(np.diff(bg.raw[h,b]))<=.14))
    for k in starts:
        current=bg.xy(j,np.array([k,k+1]))@bg.rot[j].T+bg.offset[j]
        distances=np.linalg.norm(xyz[ii[:,None]+[0,1]]-current,axis=2)
        choice=int(np.argmin(distances.max(1)))
        yield k,int(b[ii[choice]]),float(distances[choice].max())
