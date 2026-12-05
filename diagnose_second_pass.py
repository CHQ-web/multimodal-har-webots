"""Read-only diagnosis of the frozen second-pass mechanism on train/validation.

Replay cached detector observations through unchanged ByteTrack and the frozen
variant D. Log both stages, every low detection, raw scan and cluster geometry.
Simulator annotations are joined ONLY after tracking, for diagnostic scoring.
No test scene data is opened, and no frozen artifact is modified.
"""
import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import supervision as sv
from scipy.optimize import linear_sum_assignment
from trackers.utils.iou import IoU

from baseline_eval_common import DATA, RESULTS, ROOT, PROTOCOL, rows, sha256, box, iou_matrix
from association_variants import SecondPassIoU, make_tracker
from run_association_variants import load_scene, a_replay_check, run_tracker, verify_frozen, FREEZE
from webots_lidar_geometry import floor_intersection, scan_clusters, associate


class AuditMetric(SecondPassIoU):
    """Instrument D without modifying the similarity or tracker lifecycle."""
    def begin(self, frame, detections):
        super().begin(frame, detections)
        self.first = None
        self.second = None

    def compute(self, boxes_1, boxes_2):
        before = IoU().compute(boxes_1, boxes_2)
        score = super().compute(boxes_1, boxes_2)
        record = (np.array(boxes_1, copy=True), np.array(boxes_2, copy=True), before.copy(), score.copy())
        if self.calls == 1:
            np.testing.assert_array_equal(before, score)
            self.first = record
        else:
            self.second = record
        return score


def scan_details(path, meta, clusters):
    beams = defaultdict(dict)
    rl = np.asarray(meta['lidar_rotation_matrix']).reshape(3, 3)
    tl = np.asarray(meta['lidar_position'])
    n = int(meta['lidar_resolution'])
    for r in rows(path):
        frame, beam = int(r['frame']), int(r['beam'])
        if r['valid'] == '1':
            p = np.array([float(r[k]) for k in ('x', 'y', 'z')])
            beams[frame][beam] = (rl @ p + tl)[:2]
    output = {}
    for f in range(1, meta['frames'] + 1):
        points = np.array(list(beams[f].values()), dtype=float).reshape(-1, 2)
        raw = scan_clusters(beams[f], n, .35, 1, float('inf'))
        filtered = [c for c in raw if c['point_count'] >= 2 and c['span_m'] <= 1.2]
        # Ensure raw split/filters describe exactly the production clusters.
        actual = clusters.get(f, [])
        if len(filtered) != len(actual):
            raise RuntimeError(f'Cluster mismatch at frame {f}')
        for a, b in zip(filtered, actual):
            np.testing.assert_allclose(a['center'], b['center'])
        output[f] = (points, raw, actual)
    return output


def nearest(point, candidates):
    if point is None or len(candidates) == 0:
        return None
    d = np.linalg.norm(np.asarray(candidates) - point, axis=1)
    return float(d.min())


def matches_from_score(score, threshold):
    if not score.size:
        return {}
    r, c = linear_sum_assignment(score, maximize=True)
    return {int(j): int(i) for i, j in zip(r, c) if score[i, j] >= threshold}


def replay(entry, data, cfg):
    meta, detections, clusters = data
    metric = AuditMetric('D', cfg['alpha'], cfg['weight'], cfg['gate'], meta, clusters)
    tracker = make_tracker(float(meta['fps']), metric)
    details = scan_details(DATA / entry['scene'] / 'lidar.csv', meta, clusters)
    frame_rows, det_rows, records = [], [], []
    for frame in range(1, int(meta['frames']) + 1):
        ds = detections.get(frame, [])
        boxes = np.array([d[1:] for d in ds], dtype=np.float32).reshape(-1, 4)
        conf = np.array([d[0] for d in ds], dtype=np.float32)
        ids = np.arange(len(ds), dtype=int)
        det = sv.Detections(xyxy=boxes, confidence=conf, class_id=np.zeros(len(ds), dtype=int), data={'source_index': ids})
        metric.begin(frame, det)
        out = tracker.update(det)
        assigned = {int(idx): int(tid) for idx, tid in zip(out.data.get('source_index', []), out.tracker_id) if tid >= 0}
        records.extend((frame, int(tid), *map(int, b)) for b, tid in zip(out.xyxy, out.tracker_id) if tid >= 0)
        high_ids = np.flatnonzero(conf >= .5)
        low_ids = np.flatnonzero(conf < .5)
        if metric.second is None:
            if metric.calls != 0:
                raise RuntimeError('Unexpected ByteTrack stage call count')
            track_boxes = np.empty((0, 4)); base = score = np.empty((0, len(low_ids)))
            first_tracks = 0
        else:
            track_boxes, low_boxes, base, score = metric.second
            first_tracks = len(metric.first[0])
            np.testing.assert_array_equal(low_boxes, boxes[low_ids])
        remaining = len(track_boxes)
        # Same geometry gate used in D, including one-to-one assignment, even
        # for skipped frames to diagnose hypothetical sensor availability.
        points, raw, kept = details[frame]
        feet = [floor_intersection(b, meta) for b in boxes]
        low_feet = [feet[i] for i in low_ids]
        matched = associate(low_feet, kept, cfg['gate'])
        assignments = matches_from_score(score, tracker.minimum_iou_threshold)
        previous = clusters.get(frame - 1, [])
        track_feet = [floor_intersection(b, meta) for b in track_boxes]
        frame_row = {'scene':entry['scene'], 'split':entry['split'], 'case':entry['case'], 'frame':frame,
                     'high_detections':len(high_ids), 'low_detections':len(low_ids), 'first_pass_tracks':first_tracks,
                     'remaining_tracks':remaining, 'second_pass_pairs':int(base.size), 'valid_beams':len(points),
                     'raw_segments':len(raw), 'kept_clusters':len(kept), 'cluster_rejected_small':sum(c['point_count'] < 2 for c in raw),
                     'cluster_rejected_wide':sum(c['point_count'] >= 2 and c['span_m'] > 1.2 for c in raw),
                     'stage2_matched_low':sum(int(i) in assigned for i in low_ids)}
        frame_rows.append(frame_row)
        low_index = {int(i):j for j,i in enumerate(low_ids)}
        for idx, b in enumerate(boxes):
            f = feet[idx]; j = low_index.get(idx)
            nearest_kept = nearest(f, [c['center'] for c in kept])
            nearest_raw = nearest(f, points)
            nearby_raw = [c for c in raw if f is not None and np.linalg.norm(c['center'] - f) <= cfg['gate']]
            nearby_small = sum(c['point_count'] < 2 for c in nearby_raw)
            nearby_wide = sum(c['point_count'] >= 2 and c['span_m'] > 1.2 for c in nearby_raw)
            nearby_rejected = nearby_small + nearby_wide
            # For low detections, classify geometry independent of whether the
            # tracker has remaining rows. This exposes both bottlenecks.
            if f is None: geometry = 'invalid_floor_projection'
            elif len(points) == 0: geometry = 'no_valid_scan_returns'
            elif nearest_kept is None or nearest_kept > cfg['gate']:
                if nearby_rejected: geometry = 'nearby_segment_filtered'
                elif nearest_raw is not None and nearest_raw <= cfg['gate']: geometry = 'nearby_returns_no_eligible_cluster_center'
                else: geometry = 'no_returns_within_gate'
            elif j is not None and j not in matched: geometry = 'one_to_one_cluster_conflict'
            else: geometry = 'within_gate'
            reliability = None; residual = None; pair_penalty = None; selected_lidar_penalty = None
            if j is not None and j in matched:
                k, residual = matched[j]
                c = kept[k]
                temporal_distance = nearest(c['center'], [p['center'] for p in previous])
                temporal = max(0., 1. - (temporal_distance if temporal_distance is not None else cfg['gate']) / cfg['gate'])
                reliability = min(1., c['point_count']/6.) * max(0., 1.-residual/cfg['gate']) * temporal
                penalties = [cfg['weight'] * reliability * min(np.linalg.norm(t-c['center'])/cfg['gate'],1.) if t is not None else 0. for t in track_feet]
                pair_penalty = float(max(penalties, default=0.))
                if j in assignments: selected_lidar_penalty = float(penalties[assignments[j]])
            visual_ok = bool(j is not None and remaining and np.any(base[:,j] >= tracker.minimum_iou_threshold))
            d_eligible = bool(j is not None and remaining and j in matched)
            if j is None: stage = 'high_confidence'
            elif not remaining: stage = 'no_remaining_track'
            elif not d_eligible: stage = 'no_eligible_lidar_match'
            elif not any(t is not None for t in track_feet): stage = 'invalid_track_projection'
            elif not pair_penalty: stage = 'zero_reliability_or_cost'
            else: stage = 'nonzero_lidar_cost'
            det_rows.append({'scene':entry['scene'], 'split':entry['split'], 'case':entry['case'], 'frame':frame,
                 'index':idx, 'confidence':float(conf[idx]), 'bbox':b.astype(float).tolist(), 'is_low':j is not None,
                 'track_id':assigned.get(idx), 'stage':stage, 'geometry':geometry,
                 'remaining_tracks':remaining, 'visual_candidate':visual_ok, 'eligible_lidar':d_eligible,
                 'hypothetical_lidar_match':bool(j is not None and j in matched),
                 'foot_xy':f.tolist() if f is not None else None, 'nearest_beam_m':nearest_raw,
                 'nearest_kept_cluster_m':nearest_kept, 'nearby_rejected_segments':nearby_rejected,
                 'nearby_small_segments':nearby_small, 'nearby_wide_segments':nearby_wide,
                 'match_residual_m':residual, 'reliability':None if reliability is None else float(reliability),
                 'max_lidar_cost':pair_penalty, 'assigned_lidar_cost':selected_lidar_penalty,
                 'max_candidate_iou':float(base[:,j].max()) if j is not None and remaining else None})
    expected, stats, _ = run_tracker(data, 'D', cfg['alpha'], cfg['weight'], cfg['gate'])
    if records != expected:
        raise RuntimeError(f'Instrumented D replay changed output: {entry["scene"]}')
    if sum(r['second_pass_pairs'] for r in frame_rows) != stats.get('candidate_pairs', 0):
        raise RuntimeError('Second-pass statistics mismatch')
    return frame_rows, det_rows, details, stats


def join_diagnostic_gt(entry, det_rows, details):
    """Post hoc diagnostic only: nearest visible GT box and actor centre."""
    gt = defaultdict(list)
    for r in rows(DATA / entry['scene'] / 'ground_truth.csv'):
        if r['visible'] == '1':
            gt[int(r['frame'])].append((r['person_id'], box(r), np.array([float(r['x']),float(r['y'])])))
    by_frame = defaultdict(list)
    for d in det_rows: by_frame[d['frame']].append(d)
    for f, ds in by_frame.items():
        people = gt[f]
        sim = iou_matrix([p[1] for p in people], [d['bbox'] for d in ds])
        for j,d in enumerate(ds):
            idx = int(sim[:,j].argmax()) if len(people) else None
            best = float(sim[idx,j]) if idx is not None else 0.
            is_gt = best >= .5
            d['best_gt_iou'] = best
            d['gt_person'] = people[idx][0] if is_gt else None
            d['same_gt_has_high_detection'] = bool(is_gt and any(not h['is_low'] and sim[idx,k] >= .5 for k,h in enumerate(ds)))
            if is_gt:
                g = people[idx][2]; pts, _, cs = details[f]
                d['gt_actor_xy'] = g.tolist()
                d['gt_foot_error_m'] = float(np.linalg.norm(np.array(d['foot_xy'])-g)) if d['foot_xy'] is not None else None
                d['gt_nearest_beam_m'] = nearest(g, pts)
                d['gt_nearest_cluster_m'] = nearest(g, [c['center'] for c in cs])
            else:
                d.update(gt_actor_xy=None,gt_foot_error_m=None,gt_nearest_beam_m=None,gt_nearest_cluster_m=None)


def distribution(values):
    x = np.asarray([v for v in values if v is not None], dtype=float)
    return {'n':len(x),'median':float(np.median(x)) if len(x) else None,'p90':float(np.quantile(x,.9)) if len(x) else None}


def summarize(fr, det):
    low = [r for r in det if r['is_low']]
    active = [r for r in low if r['remaining_tracks']]
    eligible = [r for r in active if r['eligible_lidar']]
    true_low = [r for r in low if r['gt_person'] is not None]
    true_active = [r for r in active if r['gt_person'] is not None]
    geometry = lambda data: dict(Counter(r['geometry'] for r in data))
    measures = lambda data: {k:distribution(r[k] for r in data) for k in ('nearest_beam_m','nearest_kept_cluster_m','gt_foot_error_m','gt_nearest_beam_m','gt_nearest_cluster_m')}
    return {'frames':len(fr),'detections':len(det),'low_detections':len(low),'low_detection_frames':sum(r['low_detections']>0 for r in fr),
            'second_pass_frames':sum(r['second_pass_pairs']>0 for r in fr),'second_pass_pairs':sum(r['second_pass_pairs'] for r in fr),
            'second_pass_frames_multiple_remaining_tracks':sum(r['second_pass_pairs']>0 and r['remaining_tracks']>1 for r in fr),
            'low_no_initial_tracks':sum(r['low_detections'] for r in fr if r['first_pass_tracks']==0),
            'low_all_existing_tracks_matched_first_pass':sum(r['low_detections'] for r in fr if r['first_pass_tracks']>0 and r['remaining_tracks']==0),
            'low_without_remaining_track':len(low)-len(active),'low_with_remaining_track':len(active),
            'low_with_visual_iou_candidate':sum(r['visual_candidate'] for r in active),
            'eligible_lidar_detections':len(eligible),'nonzero_lidar_cost_detections':sum(r['stage']=='nonzero_lidar_cost' for r in active),
            'matched_low_detections':sum(r['track_id'] is not None for r in active),'matched_low_with_nonzero_lidar_cost':sum((r['assigned_lidar_cost'] or 0)>0 for r in active),
            'low_matching_visible_gt_iou_05':len(true_low),'low_same_gt_has_high_detection':sum(r['same_gt_has_high_detection'] for r in true_low),
            'active_low_matching_visible_gt_iou_05':len(true_active), 'active_low_same_gt_has_high_detection':sum(r['same_gt_has_high_detection'] for r in true_active),
            'all_low_geometry':geometry(low),'active_low_geometry':geometry(active),'active_gt_low_geometry':geometry(true_active),
            'active_filtered_segment_types':dict(Counter('both' if r['nearby_small_segments'] and r['nearby_wide_segments'] else 'too_few_points' if r['nearby_small_segments'] else 'too_wide' for r in active if r['geometry']=='nearby_segment_filtered')),
            'low_stage_reasons':dict(Counter(r['stage'] for r in low)), 'eligible_reliability':distribution(r['reliability'] for r in eligible),
            'geometry_distance_all_low':measures(low),'geometry_distance_active_low':measures(active),
            'geometry_distance_high_gt':measures([r for r in det if not r['is_low'] and r['gt_person'] is not None]),
            'empty_scan_frames':sum(r['valid_beams']==0 for r in fr),'median_clusters_per_frame':float(np.median([r['kept_clusters'] for r in fr]))}


def write_jsonl(path, data):
    with path.open('w',encoding='utf-8') as f:
        for row in data: f.write(json.dumps(row,allow_nan=False)+'\n')


def plot_summary(path, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={'width_ratios':[1.05,1]})
    labels=['All low-confidence boxes','Remaining track exists','Eligible LiDAR match','Nonzero LiDAR cost','Matched: nonzero LiDAR cost']
    keys=['low_detections','low_with_remaining_track','eligible_lidar_detections','nonzero_lidar_cost_detections','matched_low_with_nonzero_lidar_cost']
    vals=[summary[k] for k in keys]
    bars=axes[0].barh(labels,vals,color=['#4477AA','#6699CC','#228877','#44AA99','#117766'])
    axes[0].bar_label(bars,padding=4); axes[0].invert_yaxis(); axes[0].set_xlim(0,max(vals)*1.18+1)
    axes[0].set(title='Association opportunities',xlabel='Detection count')
    geom_names={'within_gate':'Eligible cluster match','nearby_segment_filtered':'Nearby segment rejected','one_to_one_cluster_conflict':'One-to-one conflict','no_returns_within_gate':'No returns within gate','nearby_returns_no_eligible_cluster_center':'No eligible cluster center','no_valid_scan_returns':'No valid scan returns','invalid_floor_projection':'Invalid floor projection'}
    geom=sorted(summary['active_low_geometry'].items(),key=lambda p:p[1],reverse=True)
    if geom:
        bars=axes[1].barh([geom_names[k] for k,v in geom],[v for k,v in geom],color=['#228877' if k=='within_gate' else '#CC8866' for k,v in geom])
        axes[1].bar_label(bars,padding=4); axes[1].invert_yaxis(); axes[1].set_xlim(0,max(v for k,v in geom)*1.2+1)
    axes[1].set(title='Geometry outcomes (remaining track exists)',xlabel='Detection count')
    fig.suptitle('Frozen variant D: development-set second-pass diagnostics',fontsize=14)
    fig.tight_layout(); fig.savefig(path,dpi=180,bbox_inches='tight'); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=('train','validation','both'),default='both')
    args=parser.parse_args()
    frozen=verify_frozen(); cfg=frozen['configs']['D']
    proto=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    manifest_path=DATA / 'dataset_manifest.json'
    if sha256(manifest_path)!=proto['manifest_sha256']: raise RuntimeError('Manifest changed')
    splits={'train','validation'} if args.split=='both' else {args.split}
    entries=[e for e in json.loads(manifest_path.read_text(encoding='utf-8'))['sequences'] if e['split'] in splits]
    fr, det, scenes=[],[],[]
    for e in entries:
        if e['split'] not in {'train','validation'}: raise RuntimeError('Test forbidden')
        if sha256(DATA/e['scene']/'ground_truth.csv')!=e['summary']['sha256']['ground_truth.csv']: raise RuntimeError('GT changed')
        data=load_scene(e); a_replay_check(e['scene'],data)
        f,d,details,stats=replay(e,data,cfg)
        join_diagnostic_gt(e,d,details)
        s=summarize(f,d)
        scenes.append({'scene':e['scene'],'split':e['split'],'case':e['case'],**s,'frozen_D_stats':stats})
        fr.extend(f); det.extend(d)
        print(e['scene'],f"low={s['low_detections']} active={s['low_with_remaining_track']} eligible={s['eligible_lidar_detections']} nonzero={s['nonzero_lidar_cost_detections']}",flush=True)
    output=RESULTS/'association_diagnostics'/datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    report={'scope':'train/validation cached replay only; no test data; GT joined only after tracking',
            'frozen_bcd_sha256':sha256(FREEZE),'frozen_D_config':cfg,'script_sha256':sha256(ROOT/'diagnose_second_pass.py'),
            'aggregate':summarize(fr,det),'by_split':{s:summarize([r for r in fr if r['split']==s],[r for r in det if r['split']==s]) for s in sorted(splits)},
            'per_scene':scenes}
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    write_jsonl(output/'frames.jsonl',fr)
    write_jsonl(output/'detections.jsonl',det)
    plot_summary(output/'diagnostic_summary.png',report['aggregate'])
    print('Report:',output,flush=True)
    print(json.dumps(report['aggregate'],indent=2),flush=True)


if __name__=='__main__': main()
