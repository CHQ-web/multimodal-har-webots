"""D-v2: causal track history and uncertainty-aware planar LiDAR association.

Only ByteTrack's second similarity matrix changes. No simulator actor labels,
future observations, appearance identities or test data are used by this module.
"""
from collections import defaultdict, deque, Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from trackers.utils.iou import IoU
import supervision as sv
from association_variants import make_tracker
from diagnose_second_pass import matches_from_score
from webots_lidar_geometry import floor_intersection


def project(box,meta):
    p=floor_intersection(box,meta)
    if p is None or not np.isfinite(p).all() or np.linalg.norm(p-np.asarray(meta['camera_position'])[:2])>15:
        return None
    return p


def history_prediction(samples,frame,fps):
    """Robust constant-velocity prediction with age/residual uncertainty.

    Samples are (frame, high-confidence measured ground point, box height).
    Theil-Sen component-wise velocity and median back-projected position limit
    single-observation influence. Extrapolation is bounded in time and speed.
    """
    recent=[s for s in samples if 0<frame-s[0]<=20][-8:]
    if len(recent)<3 or frame-recent[-1][0]>12: return None
    t=np.array([s[0] for s in recent],float)/fps; p=np.array([s[1] for s in recent]); now=frame/fps
    slopes=np.array([(p[j]-p[i])/(t[j]-t[i]) for i in range(len(t)) for j in range(i+1,len(t)) if t[j]>t[i]])
    if not len(slopes): return None
    velocity=np.median(slopes,axis=0); speed=np.linalg.norm(velocity)
    if speed>2.5: velocity*=2.5/speed
    pred=np.median(p+(now-t)[:,None]*velocity,axis=0)
    residual=float(np.median(np.linalg.norm(p-(pred-(now-t)[:,None]*velocity),axis=1)))
    age=frame-recent[-1][0]; sigma=float(np.clip(.18+residual+.035*age,.18,.9))
    quality=float(min(1.,len(recent)/5)*np.exp(-age/12)*max(0.,1-residual/.8))
    return {'position':pred,'sigma':sigma,'quality':quality,'age':age,'height':float(np.median([s[2] for s in recent])),'residual':residual}


def visual_observation(box,confidence,expected_height,meta):
    """Approximate anisotropic ground covariance through the projection Jacobian.

    Low confidence and vertical truncation inflate image-plane uncertainty.
    Broad spatial uncertainty also attenuates the strength of evidence, so it
    cannot automatically reward a poor observation merely by widening a gate.
    """
    b=np.asarray(box,dtype=float); pos=project(b,meta)
    if pos is None: return None
    w,h=b[2]-b[0],b[3]-b[1]
    shrink=max(0.,1-h/max(expected_height,1.)); weak=max(0.,1-confidence/.5)
    sx=max(3.,.045*w)*(1+1.5*weak+shrink)
    sy=max(4.,.055*h)*(1+2*weak+3*shrink)
    columns=[]
    for delta in (np.array([1,0,1,0]),np.array([0,1,0,1])):
        lo,hi=project(b-delta,meta),project(b+delta,meta)
        if lo is None or hi is None: return None
        columns.append((hi-lo)/2)
    jac=np.column_stack(columns); cov=jac@np.diag([sx*sx,sy*sy])@jac.T+np.eye(2)*.08**2
    # Cap eigenvalues to avoid unstable inverse for near-horizon rays.
    vals,vecs=np.linalg.eigh(cov); cov=vecs@np.diag(np.clip(vals,.08**2,2.0**2))@vecs.T
    certainty=float(np.sqrt(.30**2/(.30**2+np.trace(cov)/2)))
    return pos,cov,certainty,shrink


def compatibility(obs,reference,sigma):
    pos,cov,certainty,shrink=obs; diff=pos-reference
    d2=float(diff@np.linalg.solve(cov+np.eye(2)*sigma**2,diff))
    return float(2*np.exp(-.5*min(d2,50.))-1),d2


def track_cluster_matches(refs,clusters,gate):
    """One-to-one track-to-cluster assignment; high-pass tracks reserve evidence."""
    if not clusters: return {},np.empty((len(refs),0))
    centers=np.asarray([c['center'] for c in clusters]); dist=np.full((len(refs),len(clusters)),np.inf)
    for i,r in enumerate(refs):
        if r is not None: dist[i]=np.linalg.norm(centers-r,axis=1)
    cost=np.where(dist<=gate,dist,1e6); rr,cc=linear_sum_assignment(cost)
    return {int(i):int(j) for i,j in zip(rr,cc) if cost[i,j]<1e6},dist


class HistoryFusionIoU(IoU):
    def __init__(self,meta,clusters,alpha,history_weight,lidar_weight,gate=.8):
        self.meta=meta; self.clusters=clusters; self.alpha=alpha; self.history_weight=history_weight; self.lidar_weight=lidar_weight; self.gate=gate
        self.history=defaultdict(lambda:deque(maxlen=12)); self.tracker=None; self.stats=Counter(); self.audit=[]; self.frame_audit=[]

    def begin(self,frame,det):
        self.frame=frame; self.calls=0; self.det=det; self.low=det.xyxy[det.confidence<.5]; self.conf=det.confidence[det.confidence<.5]; self.high=det.xyxy[det.confidence>=.5]
        self.first=None; self.second=None

    def compute(self,boxes_1,boxes_2):
        base=super().compute(boxes_1,boxes_2); self.calls+=1
        if self.calls==1:
            # The installed ByteTrack implementation calls this after predict
            # and prune; its row order is exactly the current track list.
            if len(self.tracker.tracks)!=len(boxes_1) or not np.array_equal(boxes_2,self.high): raise RuntimeError('ByteTrack high-pass contract changed')
            self.track_ids=[t.tracker_id for t in self.tracker.tracks]; self.predicted=np.array(boxes_1,copy=True)
            matched,remaining,_=self.tracker._get_associated_indices(base,self.tracker.minimum_iou_threshold)
            self.remaining=list(remaining); self.high_assoc=dict(matched); self.first=base.copy()
            return base
        if self.calls!=2 or not np.array_equal(boxes_2,self.low) or not np.array_equal(boxes_1,self.predicted[self.remaining] if self.remaining else np.empty((0,4))): raise RuntimeError('ByteTrack low-pass contract changed')
        visual=base.astype(float)-self.alpha*(1-self.conf[None,:]/.5) if base.size else base.copy()
        score=visual.copy(); history_only=visual.copy(); pair_costs={}
        if base.size:
            self.stats['second_pass_frames']+=1; self.stats['candidate_pairs']+=base.size; self.stats['multi_remaining_frames']+=int(len(boxes_1)>1)
            predictions=[history_prediction(self.history[i],self.frame,float(self.meta['fps'])) if i>=0 else None for i in self.track_ids]
            refs=[]
            for i,p in enumerate(predictions):
                # Reserve clusters for tracks already associated in pass one.
                high=project(self.high[self.high_assoc[i]],self.meta) if i in self.high_assoc else None
                refs.append(high if high is not None else p['position'] if p is not None else None)
            clusters=self.clusters.get(self.frame,[]) if self.lidar_weight>0 else []
            prev=self.clusters.get(self.frame-1,[]) if self.lidar_weight>0 else []
            matched,dist=track_cluster_matches(refs,clusters,self.gate)
            for i,full_i in enumerate(self.remaining):
                h=predictions[full_i]
                if h is None or h['quality']<=0: continue
                self.stats['history_supported_tracks']+=1
                k=matched.get(full_i); reliability=0.; cluster=None
                if k is not None:
                    cluster=clusters[k]; center=cluster['center']; residual=float(dist[full_i,k])
                    temporal_dist=min((np.linalg.norm(center-c['center']) for c in prev),default=np.inf)
                    temporal=float(np.exp(-.5*(temporal_dist/.35)**2)) if temporal_dist<=self.gate else 0.
                    support=min(1.,cluster['point_count']/6.)
                    innovation=float(np.exp(-.5*(residual/(h['sigma']+.2))**2))
                    alternatives=[float(dist[n,k]) for n in range(len(refs)) if n!=full_i and np.isfinite(dist[n,k])]
                    margin=float(np.clip((min(alternatives,default=self.gate+residual)-residual+.15)/.4,0,1))
                    reliability=support*temporal*innovation*margin*h['quality']
                    self.stats['history_lidar_matched_tracks']+=1
                for j,b in enumerate(boxes_2):
                    # Do not create associations that fail the original raw IoU gate.
                    if base[i,j]<self.tracker.minimum_iou_threshold: continue
                    obs=visual_observation(b,float(self.conf[j]),h['height'],self.meta)
                    if obs is None: continue
                    hs,hd2=compatibility(obs,h['position'],h['sigma']); certainty=obs[2]
                    hist_delta=self.history_weight*h['quality']*certainty*hs
                    history_only[i,j]+=hist_delta; lidar_delta=0.; ld2=None
                    if cluster is not None and reliability>0:
                        ls,ld2=compatibility(obs,cluster['center'],.22+h['sigma']*.25)
                        lidar_delta=self.lidar_weight*reliability*certainty*ls
                        self.stats['nonzero_lidar_pairs']+=int(abs(lidar_delta)>1e-9)
                    score[i,j]+=hist_delta+lidar_delta
                    pair_costs[(i,j)]=(hist_delta,lidar_delta)
                    self.audit.append({'frame':self.frame,'track_id':self.track_ids[full_i],'low_index':j,'base_iou':float(base[i,j]),'confidence':float(self.conf[j]),'history_age':h['age'],'history_sigma_m':h['sigma'],'history_quality':h['quality'],'visual_sigma_m':float(np.sqrt(np.trace(obs[1])/2)),'visual_certainty':certainty,'bbox_height_shrink':obs[3],'history_mahalanobis2':hd2,'lidar_cluster_id':k,'lidar_reliability':reliability,'lidar_mahalanobis2':ld2,'history_delta':hist_delta,'lidar_delta':lidar_delta,'combined_similarity':float(score[i,j])})
        self.second=(base.copy(),visual,history_only,score.copy(),pair_costs)
        return score

    def finish(self,tracked):
        assigned={int(i):int(t) for i,t in zip(tracked.data.get('source_index',[]),tracked.tracker_id) if t>=0}
        if self.second is not None:
            base,visual,history_only,score,costs=self.second; th=self.tracker.minimum_iou_threshold
            selected=matches_from_score(score,th); b=matches_from_score(visual,th); hh=matches_from_score(history_only,th)
            low_idx=np.flatnonzero(self.det.confidence<.5)
            if set(selected)!={j for j,i in enumerate(low_idx) if int(i) in assigned}: raise RuntimeError('Assignment audit mismatch')
            applied=sum(abs(costs.get((i,j),(0.,0.))[1])>1e-9 for j,i in selected.items())
            self.stats['selected_low_matches']+=len(selected); self.stats['selected_matches_with_lidar']+=applied
            self.stats['changed_vs_B_frames']+=int(selected!=b); self.stats['changed_vs_history_frames']+=int(selected!=hh)
            self.frame_audit.append({'frame':self.frame,'remaining_tracks':base.shape[0],'candidate_pairs':base.size,'selected':len(selected),'selected_with_lidar':applied,'changed_vs_B':selected!=b,'changed_vs_history':selected!=hh})
        # History is updated only after completion, using high-confidence
        # detections; previous low matches cannot contaminate the history.
        for i,tid in assigned.items():
            c=float(self.det.confidence[i]); b=self.det.xyxy[i]
            if c<.6: continue
            p=project(b,self.meta); h=float(b[3]-b[1]); recent=self.history[tid]
            if p is None: continue
            if len(recent)>=3 and self.frame-recent[-1][0]<=12 and h<.65*np.median([s[2] for s in recent]): continue
            recent.append((self.frame,p,h))


def replay(data,alpha,history_weight,lidar_weight,gate=.8):
    meta,det,clusters=data; metric=HistoryFusionIoU(meta,clusters,alpha,history_weight,lidar_weight,gate)
    tracker=make_tracker(float(meta['fps']),metric); metric.tracker=tracker; records=[]
    for frame in range(1,int(meta['frames'])+1):
        rows=det.get(frame,[]); b=np.array([r[1:] for r in rows],dtype=np.float32).reshape(-1,4); c=np.array([r[0] for r in rows],dtype=np.float32)
        d=sv.Detections(xyxy=b,confidence=c,class_id=np.zeros(len(c),dtype=int),data={'source_index':np.arange(len(c),dtype=int)})
        metric.begin(frame,d); tracked=tracker.update(d); metric.finish(tracked)
        records.extend((frame,int(tid),*map(int,box)) for box,tid in zip(tracked.xyxy,tracked.tracker_id) if tid>=0)
    return records,dict(metric.stats),metric.audit,metric.frame_audit
