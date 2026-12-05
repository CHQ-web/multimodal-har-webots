"""Select B/C/D on validation only, freeze, and replay cached observations.

All raw detections and RTMO poses are from A. Ground truth is never passed
to the tracker or to skeleton association. Each output is separate from A.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from baseline_eval_common import ROOT, DATA, RESULTS, PROTOCOL, rows, sha256, read_gt, iou_matrix, load_frozen_test
from association_variants import cluster_sequence, run_tracker
from webots_pose_association import compute_iou, skeleton_box, IOU_THRESHOLD, KEYPOINT_THRESHOLD

OUT = RESULTS / 'association_variants'
FREEZE = OUT / 'frozen_bcd.json'
SOURCES = ('association_variants.py', 'run_association_variants.py', 'webots_lidar_geometry.py',
           'baseline_eval_common.py', 'evaluate_baseline_action.py', 'evaluate_baseline_tracking.py',
           'webots_pose_association.py')
TRACK_FIELDS = ('frame', 'track_id', 'x1', 'y1', 'x2', 'y2')


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding='utf-8')


def write_rows(path, header, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(data)


def load_scene(entry):
    scene = entry['scene']
    src, derived = DATA / scene, RESULTS / scene
    for name in ('metadata.json', 'lidar.csv'):
        if sha256(src / name) != entry['summary']['sha256'][name]:
            raise RuntimeError(f'Source hash mismatch: {scene}/{name}')
    for stage, name in (('tracking', 'detections.csv'), ('pose', 'pose_raw.jsonl')):
        receipt = json.loads((derived / stage / 'batch_receipt.json').read_text(encoding='utf-8'))
        if sha256(derived / stage / name) != receipt['outputs'][name]:
            raise RuntimeError(f'Cached observation changed: {scene}/{name}')
    meta = json.loads((src / 'metadata.json').read_text(encoding='utf-8'))
    det = defaultdict(list)
    for r in rows(derived / 'tracking/detections.csv'):
        det[int(r['frame'])].append(tuple(float(r[k]) for k in ('confidence', 'x1', 'y1', 'x2', 'y2')))
    return meta, det, cluster_sequence(rows(src / 'lidar.csv'), meta)


def a_replay_check(scene, data):
    actual, _, _ = run_tracker(data, 'A')
    expected = [tuple(int(r[k]) for k in TRACK_FIELDS) for r in rows(RESULTS / scene / 'tracking/trajectories.csv')]
    if sorted(actual) != sorted(expected):
        raise RuntimeError(f'Cached detections do not reproduce A: {scene}')
    return len(actual)


def id_counts(gt, records):
    """Global identity matching counts, equivalent to Identity at IoU 0.5."""
    tracks = defaultdict(list)
    for frame, tid, *box in records:
        tracks[frame].append((tid, box))
    g_ids = sorted({g['person_id'] for gs in gt.values() for g in gs})
    t_ids = sorted({t[0] for ts in tracks.values() for t in ts})
    gmap, tmap = {v: i for i, v in enumerate(g_ids)}, {v: i for i, v in enumerate(t_ids)}
    pair_counts = np.zeros((len(g_ids), len(t_ids)), dtype=int)
    for f, gs in gt.items():
        ts = tracks[f]
        ii, jj = np.nonzero(iou_matrix([g['box'] for g in gs], [t[1] for t in ts]) >= 0.5)
        for i, j in zip(ii, jj):
            pair_counts[gmap[gs[i]['person_id']], tmap[ts[j][0]]] += 1
    ii, jj = linear_sum_assignment(pair_counts, maximize=True)
    return int(pair_counts[ii, jj].sum()), sum(map(len, gt.values())) + len(records)


def candidate_scores(entries, cached, group, alpha, weight, gate):
    tp, denom = 0, 0
    per_scene = []
    for e in entries:
        scene = e['scene']
        tracks, stats, _ = run_tracker(cached[scene], group, alpha, weight, gate)
        true, total = id_counts(read_gt(scene), tracks)
        tp += true; denom += total
        per_scene.append({'scene': scene, 'IDF1': 2 * true / max(total, 1), **stats})
    return {'group': group, 'alpha': alpha, 'weight': weight, 'gate': gate,
            'validation_IDF1': 2 * tp / max(denom, 1), 'per_scene': per_scene}


def skeleton_associate(scene, records, out):
    """Same matching/thresholds as the frozen webots_pose_association module."""
    tracks = defaultdict(list)
    for f, tid, *box in records:
        tracks[f].append((tid, box))
    poses = {p['frame']: p for p in map(json.loads, (RESULTS / scene / 'pose/pose_raw.jsonl').read_text(encoding='utf-8').splitlines())}
    joints, pairs = [], []
    for f, people in sorted(tracks.items()):
        pose = poses[f]
        kp = np.asarray(pose['keypoints'], dtype=float).reshape(-1, 17, 2)
        conf = np.asarray(pose['scores'], dtype=float).reshape(-1, 17)
        pose_boxes = [skeleton_box(k, s) for k, s in zip(kp, conf)]
        cost = np.full((len(people), len(pose_boxes)), 1e6)
        for i, (_, box) in enumerate(people):
            for j, pb in enumerate(pose_boxes):
                if pb is not None:
                    iou = compute_iou(box, pb)
                    if iou >= IOU_THRESHOLD:
                        cost[i, j] = 1 - iou
        rr, cc = linear_sum_assignment(cost)
        match = {i: j for i, j in zip(rr, cc) if cost[i, j] < 1e6}
        for i, (tid, _) in enumerate(people):
            j = match.get(i)
            pairs.append([f, pose['timestamp'], tid, j if j is not None else '',
                          1 - cost[i, j] if j is not None else '', int(j is not None)])
            for k in range(17):
                x, y, c = (*kp[j, k], conf[j, k]) if j is not None else (np.nan, np.nan, 0)
                valid = int(np.isfinite([x, y, c]).all() and c >= KEYPOINT_THRESHOLD)
                joints.append([f, tid, k, x if valid else '', y if valid else '', c if np.isfinite(c) else 0, valid])
    write_rows(out / 'association/keypoints.csv', ['frame', 'track_id', 'joint_id', 'x', 'y', 'confidence', 'valid'], joints)
    write_rows(out / 'association/associations.csv', ['frame', 'timestamp', 'track_id', 'pose_index', 'iou', 'matched'], pairs)


def select(entries):
    if FREEZE.exists():
        raise RuntimeError('BCD protocol already frozen; refusing to retune')
    cached = {e['scene']: load_scene(e) for e in entries}
    for scene, data in cached.items():
        print('Validation A replay verified:', scene, a_replay_check(scene, data), flush=True)
    candidates = []
    a = candidate_scores(entries, cached, 'A', 0, 0, 0.8)
    # Predeclared grid; ties favor first (smallest penalty, default geometry).
    bs = [candidate_scores(entries, cached, 'B', a, 0, 0.8) for a in (0.05, 0.1, 0.2)]
    b = max(bs, key=lambda x: x['validation_IDF1'])
    cs = [candidate_scores(entries, cached, 'C', b['alpha'], w, g) for g in (0.8, 0.6, 1.0) for w in (0.05, 0.15, 0.30)]
    c = max(cs, key=lambda x: x['validation_IDF1'])
    # D inherits C's lambda and geometric gate to isolate reliability gating.
    d = candidate_scores(entries, cached, 'D', b['alpha'], c['weight'], c['gate'])
    candidates = [a, *bs, *cs, d]
    save_json(OUT / 'validation_grid.json', candidates)
    selected = {x['group']: {k: x[k] for k in ('group', 'alpha', 'weight', 'gate', 'validation_IDF1')} for x in (b, c, d)}
    freeze = {'baseline_protocol_sha256': sha256(PROTOCOL), 'source_sha256': {s: sha256(ROOT / s) for s in SOURCES},
              'selection': 'validation global IoU-0.5 IDF1; first candidate wins ties; D shares C weight/gate',
              'validation_scenes': [e['scene'] for e in entries], 'configs': selected,
              'test_tuning_prohibited': True, 'reliability': 'min(points/6,1) * max(0,1-camera_residual/gate) * max(0,1-nearest_previous_cluster_distance/gate)'}
    save_json(FREEZE, freeze)
    print(json.dumps(selected, indent=2), flush=True)


def verify_frozen():
    freeze = json.loads(FREEZE.read_text(encoding='utf-8'))
    if freeze['baseline_protocol_sha256'] != sha256(PROTOCOL) or not freeze['test_tuning_prohibited']:
        raise RuntimeError('Invalid variant freeze')
    for source, digest in freeze['source_sha256'].items():
        if sha256(ROOT / source) != digest:
            raise RuntimeError(f'Variant source changed: {source}')
    return freeze


def run_test(entries):
    freeze = verify_frozen()
    summary = []
    for entry in entries:
        scene = entry['scene']
        data = load_scene(entry)
        a_count = a_replay_check(scene, data)
        print('Test A replay verified:', scene, a_count, flush=True)
        for group, cfg in freeze['configs'].items():
            records, stats, audit = run_tracker(data, group, cfg['alpha'], cfg['weight'], cfg['gate'])
            out = OUT / group / scene
            write_rows(out / 'tracking/trajectories.csv', TRACK_FIELDS, records)
            write_rows(out / 'tracking/lidar_pair_audit.csv', ['frame', 'candidate_track_index', 'low_detection_index', 'confidence', 'visual_iou', 'points', 'camera_residual_m', 'track_distance_m', 'support', 'agreement', 'temporal_consistency', 'reliability', 'effective_weight_factor', 'combined_similarity'], audit)
            skeleton_associate(scene, records, out)
            summary.append({'scene': scene, 'group': group, 'records': len(records), **stats})
            print(group, scene, stats, flush=True)
    save_json(OUT / 'test_replay_receipts.json', {'frozen_sha256': sha256(FREEZE), 'scenes': summary,
              'output_sha256': {str(p.relative_to(OUT)): sha256(p) for p in OUT.glob('[BCD]/webots_test_*/*/*.csv')}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('select', 'test'))
    args = parser.parse_args()
    if args.phase == 'select':
        manifest = json.loads((DATA / 'dataset_manifest.json').read_text(encoding='utf-8'))
        select([e for e in manifest['sequences'] if e['split'] == 'validation'])
    else:
        _, entries = load_frozen_test()
        run_test(entries)


if __name__ == '__main__':
    main()
