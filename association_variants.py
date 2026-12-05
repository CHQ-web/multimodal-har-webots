"""Low-confidence association variants for the installed ByteTrack implementation.

The original tracker owns prediction, high-confidence association, lifecycle,
and assignment. Only its second similarity computation is replaced.
"""
from collections import defaultdict, Counter
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker
from trackers.utils.iou import IoU
from webots_lidar_geometry import floor_intersection, scan_clusters, associate


def make_tracker(fps, metric=None):
    return ByteTrackTracker(high_conf_det_threshold=0.5, track_activation_threshold=0.6,
                            lost_track_buffer=30, minimum_consecutive_frames=1,
                            frame_rate=fps, iou=metric)


def cluster_sequence(lidar_rows, meta):
    scans = defaultdict(dict)
    seen = defaultdict(set)
    rl = np.asarray(meta['lidar_rotation_matrix']).reshape(3, 3)
    tl = np.asarray(meta['lidar_position'])
    count = int(meta['lidar_resolution'])
    for r in lidar_rows:
        f, beam = int(r['frame']), int(r['beam'])
        if beam in seen[f]:
            raise ValueError('Duplicate LiDAR beam')
        seen[f].add(beam)
        if r['valid'] == '1':
            xyz = np.array([float(r[k]) for k in ('x', 'y', 'z')])
            if not np.isfinite(xyz).all():
                raise ValueError('Invalid scan point')
            scans[f][beam] = (rl @ xyz + tl)[:2]
    if any(b != set(range(count)) for b in seen.values()):
        raise ValueError('Incomplete LiDAR beam slots')
    return {f: scan_clusters(scans[f], count, 0.35, 2, 1.2) for f in sorted(seen)}


class SecondPassIoU(IoU):
    def __init__(self, group, alpha, weight, gate, meta, clusters):
        self.group, self.alpha, self.weight, self.gate = group, alpha, weight, gate
        self.meta, self.clusters = meta, clusters
        self.stats = Counter()
        self.audit = []

    def begin(self, frame, detections):
        self.frame, self.calls = frame, 0
        self.low = detections.xyxy[detections.confidence < 0.5]
        self.conf = detections.confidence[detections.confidence < 0.5]
        self.stats['low_detections'] += len(self.low)

    def compute(self, boxes_1, boxes_2):
        base = super().compute(boxes_1, boxes_2)
        self.calls += 1
        if self.calls == 1:
            # Identical metric on high-confidence stage.
            return base
        if self.calls != 2 or not np.array_equal(boxes_2, self.low):
            raise RuntimeError('ByteTrack second-pass contract changed')
        if not base.size:
            return base
        self.stats['second_pass_frames'] += 1
        self.stats['candidate_pairs'] += base.size
        visual = base.astype(float) - self.alpha * (1 - self.conf[None, :] / 0.5)
        scores = visual.copy()
        if self.group in ('C', 'D'):
            clusters = self.clusters.get(self.frame, [])
            prev = self.clusters.get(self.frame - 1, [])
            detection_feet = [floor_intersection(b, self.meta) for b in boxes_2]
            track_feet = [floor_intersection(b, self.meta) for b in boxes_1]
            matches = associate(detection_feet, clusters, self.gate)
            self.stats['eligible_lidar_detections'] += len(matches)
            for j, (k, residual) in matches.items():
                cluster = clusters[k]
                center = cluster['center']
                # Only current and preceding scans; no identity or GT input.
                support = min(1.0, cluster['point_count'] / 6.0)
                agreement = max(0.0, 1.0 - residual / self.gate)
                temporal = max(0.0, 1.0 - min((np.linalg.norm(center - c['center']) for c in prev), default=self.gate) / self.gate)
                reliability = support * agreement * temporal
                effective = 1.0 if self.group == 'C' else reliability
                for i, foot in enumerate(track_feet):
                    if foot is None:
                        continue
                    distance = float(np.linalg.norm(foot - center))
                    lidar_cost = min(distance / self.gate, 1.0)
                    scores[i, j] -= self.weight * effective * lidar_cost
                    self.stats['lidar_pairs'] += 1
                    self.stats['nonzero_lidar_pairs'] += int(effective * lidar_cost > 0)
                    self.audit.append([self.frame, i, j, float(self.conf[j]), float(base[i, j]),
                                       cluster['point_count'], residual, distance, support, agreement,
                                       temporal, reliability, effective, float(scores[i, j])])
        self.stats['score_changed_pairs'] += int(np.count_nonzero(np.abs(scores - base) > 1e-9))
        # No new pair can pass the original IoU gate when cost increases.
        return scores


def run_tracker(scene_data, group, alpha=0.0, weight=0.0, gate=0.8):
    meta, detections, clusters = scene_data
    metric = None if group == 'A' else SecondPassIoU(group, alpha, weight, gate, meta, clusters)
    tracker = make_tracker(float(meta['fps']), metric)
    records = []
    for frame in range(1, int(meta['frames']) + 1):
        data = detections.get(frame, [])
        boxes = np.array([d[1:] for d in data], dtype=np.float32).reshape(-1, 4)
        conf = np.array([d[0] for d in data], dtype=np.float32)
        det = sv.Detections(xyxy=boxes, confidence=conf, class_id=np.zeros(len(conf), dtype=int))
        if metric is not None:
            metric.begin(frame, det)
        tracked = tracker.update(det)
        for box, tid in zip(tracked.xyxy, tracked.tracker_id):
            if tid >= 0:
                records.append((frame, int(tid), *map(int, box)))
    return records, dict(metric.stats) if metric else {}, metric.audit if metric else []
