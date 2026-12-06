"""Development candidate: extend D-v2's causal spatial evidence to pass one."""
import numpy as np
import supervision as sv

from association_variants import make_tracker
from history_lidar_association import (HistoryFusionIoU, history_prediction,
                                       visual_observation, compatibility, track_cluster_matches)
from diagnose_second_pass import matches_from_score


class DualPassIoU(HistoryFusionIoU):
    def __init__(self, meta, clusters, alpha, low_history, low_lidar, gate, high_history, high_lidar):
        super().__init__(meta, clusters, alpha, low_history, low_lidar, gate)
        self.high_history = high_history
        self.high_lidar = high_lidar

    def compute(self, boxes_1, boxes_2):
        base = super().compute(boxes_1, boxes_2)
        if self.calls != 1 or not base.size or not (self.high_history or self.high_lidar):
            return base
        threshold = self.tracker.minimum_iou_threshold
        eligible = base >= threshold
        predictions = [history_prediction(self.history[i], self.frame, float(self.meta['fps']))
                       if i >= 0 else None for i in self.track_ids]
        refs = [p['position'] if p else None for p in predictions]
        clusters = self.clusters.get(self.frame, []) if self.high_lidar else []
        previous = self.clusters.get(self.frame - 1, []) if self.high_lidar else []
        matched, dist = track_cluster_matches(refs, clusters, self.gate)
        history_score = base.astype(float).copy()
        lidar_scores = np.zeros_like(history_score)
        self.stats['high_pass_frames'] += 1
        for i, pred in enumerate(predictions):
            if pred is None or pred['quality'] <= 0:
                continue
            k = matched.get(i)
            reliability = 0.
            if k is not None:
                cluster = clusters[k]
                residual = float(dist[i,k])
                center = cluster['center']
                temporal_distance = min((np.linalg.norm(center-c['center']) for c in previous), default=np.inf)
                temporal = np.exp(-.5*(temporal_distance/.35)**2) if temporal_distance <= self.gate else 0.
                innovation = np.exp(-.5*(residual/(pred['sigma']+.2))**2)
                others = [float(dist[n,k]) for n in range(len(refs)) if n != i and np.isfinite(dist[n,k])]
                margin = np.clip((min(others, default=self.gate+residual)-residual+.15)/.4,0,1)
                reliability = min(1.,cluster['point_count']/6.) * temporal * innovation * margin * pred['quality']
            for j in np.flatnonzero(eligible[i]):
                # Only ambiguous associations receive first-pass correction.
                if eligible[i].sum() < 2 and eligible[:,j].sum() < 2:
                    continue
                conf = self.det.confidence[self.det.confidence >= .5][j]
                obs = visual_observation(boxes_2[j],float(conf),pred['height'],self.meta)
                if obs is None:
                    continue
                hs, _ = compatibility(obs,pred['position'],pred['sigma'])
                history_score[i,j] += self.high_history * pred['quality'] * obs[2] * hs
                if k is not None and reliability > 0:
                    ls, _ = compatibility(obs,clusters[k]['center'],.22+pred['sigma']*.25)
                    lidar_scores[i,j] = self.high_lidar * reliability * obs[2] * ls
        score = history_score + lidar_scores
        original = matches_from_score(base,threshold)
        history = matches_from_score(history_score,threshold)
        selected = matches_from_score(score,threshold)
        self.stats['high_changed_vs_iou_frames'] += int(selected != original)
        self.stats['high_changed_vs_history_frames'] += int(selected != history)
        self.stats['high_selected_lidar_matches'] += int(sum(abs(lidar_scores[i,j])>1e-9 for j,i in selected.items()))
        # ByteTrack uses the actual high-pass score to determine second-pass row order.
        assoc, remaining, _ = self.tracker._get_associated_indices(score, threshold)
        self.remaining = list(remaining)
        self.high_assoc = dict(assoc)
        self.first = score.copy()
        return score


def replay_dual(data, alpha, h, l, gate, hh, hl):
    meta, detections, clusters = data
    metric = DualPassIoU(meta, clusters, alpha,h,l,gate,hh,hl)
    tracker = make_tracker(float(meta['fps']),metric)
    metric.tracker = tracker
    records = []
    for frame in range(1,int(meta['frames'])+1):
        ds = detections.get(frame,[])
        boxes = np.array([r[1:] for r in ds],dtype=np.float32).reshape(-1,4)
        conf = np.array([r[0] for r in ds],dtype=np.float32)
        det = sv.Detections(xyxy=boxes,confidence=conf,class_id=np.zeros(len(conf),dtype=int),
                            data={'source_index':np.arange(len(conf),dtype=int)})
        metric.begin(frame,det)
        tracked = tracker.update(det)
        metric.finish(tracked)
        records.extend((frame,int(tid),*map(int,box)) for box,tid in zip(tracked.xyxy,tracked.tracker_id) if tid>=0)
    return records,dict(metric.stats)
