"""Causal multi-scan evidence at each real current beam. No semantic inputs."""
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree

SIZES={'L10-A':3,'L10-B':5,'L10-C':10,'L10-D':10}
RADIUS=.06


class History:
    def __init__(self,bg):
        self.bg=bg
        self.tree=lru_cache(maxsize=32)(self._tree)

    def _tree(self,h):
        idx=np.flatnonzero(self.bg.valid[h])
        return cKDTree(self.bg.xy(h,idx)),idx

    def collect(self,j,beams,compensate):
        """Array axes are current beam and scan lag. Missing returns use index -1."""
        bg=self.bg
        cur=bg.xy(j,beams)
        xy=np.broadcast_to(cur[:,None,:],(len(beams),10,2)).copy()
        ids=np.full((len(beams),10),-1,np.int32)
        ids[:,0]=beams
        seconds=np.zeros(10)
        for lag in range(1,10):
            h=j-lag
            if h<0 or bg.st[h+1]-bg.st[h]>40_000_000:
                break
            seconds[lag]=(int(bg.st[j])-int(bg.st[h]))*1e-9
            if bg.sa[h]>bg.sa[j] or (compensate and not (bg.ok[j] and bg.ok[h])):
                continue
            tree,idx=self.tree(h)
            if not len(idx):
                continue
            # Planar rigid transform from earlier laser frame to the current frame.
            if compensate:
                rot=bg.rot[j].T@bg.rot[h]
                offset=bg.rot[j].T@(bg.offset[h]-bg.offset[j])
                query=(cur-offset)@rot
            else:
                query=cur
            dist,loc=tree.query(query)
            near=tree.data[loc]
            if compensate:
                near=near@rot.T+offset
            mask=(dist<=RADIUS)&(np.linalg.norm(near-cur,axis=1)<=RADIUS)
            xy[mask,lag]=near[mask]
            ids[mask,lag]=idx[loc[mask]]
        return xy,ids,seconds


def geometry(xy,p,g,shift,project,height,leg_metrics):
    xyz=np.column_stack([xy,np.zeros(len(xy))])
    uv=project(xyz,*g.params)+[0,shift]
    foot=project(xyz-[0,0,height],*g.params)+[0,shift]
    x,y,X,Y=p['box']
    inside=((uv>=[x,y])&(uv<=[X,Y])).all(axis=1)
    legs=leg_metrics(uv,foot,p)
    raw=np.maximum.reduce([l[3] for l in legs]) if legs else np.full(len(xy),-1.)
    return np.where(inside,raw,-1.)


def accumulate(xy,ids,seconds,n,guidance=None):
    active=ids[:,:n]>=0
    cloud=xy[:,:n]
    distance=np.linalg.norm(cloud-cloud[:,:1],axis=2)
    if guidance is None:
        weights=active.astype(float)
        norm=n
    else:
        decay=np.exp(-seconds[:n]/.12)
        weights=active*decay*np.clip(guidance[:,:n],0.,1.)
        norm=decay.sum()
    mass=weights.sum(axis=1)
    centroid=(weights[:,:,None]*cloud).sum(axis=1)/np.maximum(mass[:,None],1e-9)
    # Fractional evidence. One vote per scan, penalizing dispersed observations.
    support=(weights*np.exp(-.5*(distance/.04)**2)).sum(axis=1)/norm
    return (weights>0).sum(axis=1),support,centroid


def select(points,leg,valid_time,count,n,score):
    ok=valid_time&(leg>0)
    if not ok.any():
        return 'pose_or_time',None
    ok=ok&(count>=int(np.ceil(.60*n)))
    if not ok.any():
        return 'sparse',None
    i=int(np.argmax(np.where(ok,score,-np.inf)))
    if score[i]<.55:
        return 'low_score',None
    other=ok&(np.linalg.norm(points-points[i],axis=1)>.12)
    if other.any() and score[i]-score[other].max()<.04:
        return 'ambiguous',None
    return 'accept',i


def evaluate(r,p,history,geom,shift,dt,project,height,leg_metrics):
    bg=history.bg
    j,a,b=[int(r[k]) for k in ('scan','start_beam','end_beam')]
    beams=np.arange(a,b+1)
    points=bg.xy(j,beams)
    age=(int(r['rgb_ns'])-int(bg.st[j])-np.rint(beams*dt*1e9))/1e6
    valid_time=(age>=0)&(age<=50)
    plain=history.collect(j,beams,False)
    aligned=history.collect(j,beams,True)
    aligned_leg=geometry(aligned[0].reshape(-1,2),p,geom,shift,project,height,leg_metrics).reshape(-1,10)
    current_leg=aligned_leg[:,0]
    # Preserve the L8 geometric prior and the same long-term background penalty in all groups.
    persistence=float(r['persistence'])
    prior=.30*float(r['L5_score'])+.15*min(1.,float(r['margin'])/.35)+.10*(1-persistence)-.25*persistence
    result={}
    logs=[]
    for group,n in SIZES.items():
        guided=group=='L10-D'
        pack=aligned if guided else plain
        count,support,center=accumulate(*pack,n,aligned_leg if guided else None)
        score=prior+.30*np.maximum(0,current_leg)+.15*support
        action,idx=select(points,current_leg,valid_time,count,n,score)
        record=dict(action=action,beam='',weight=0.,count=0)
        if idx is not None:
            record.update(beam=int(beams[idx]),weight=float(score[idx]),count=int(count[idx]),
                          x=float(points[idx,0]),y=float(points[idx,1]),dist=float(bg.raw[j,beams[idx]]),
                          mean_x=float(center[idx,0]),mean_y=float(center[idx,1]),age=float(age[idx]))
        result[group]=record
        logs.append(np.column_stack([count,support,score]))
    neighbor=aligned[1].copy()
    neighbor[aligned_leg<=0]=-1
    diagnostics=dict(beam=beams,leg=current_leg,time_ok=valid_time,plain=plain[1],aligned=aligned[1],
                     guided=neighbor,metrics=np.stack(logs,axis=1))
    return result,diagnostics
