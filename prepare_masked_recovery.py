"""Run fixed visual predictors, H / D-v2 tracking and track-specific ROI pose recovery."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from capture_partial_sitting import DATA, OUT, scenarios
from challenge_round2_common import (ROOT, protocol, read_json, rows, write_json, sha256,
                                    verify_file, rgb_sequence_hash, scene_dir)
from challenge_visual import detection, pose, setup_detector, setup_pose

GROUPS = ('D-v2', 'H')
HISTORY = ROOT / 'results/challenge_history_v2'
OLD_POSE = ROOT / 'results/occlusion_recovery/pose'


def extension(scene=None):
    if scene is not None:
        spec = next(s for s in scenarios() if s['scene'] == scene)
        folder = DATA / scene
        qa = read_json(folder / 'qa_report.json')
        if qa.get('partial_sitting_with_shoulder_and_hip_or_knee_frames', 0) < 32:
            raise ValueError(f'Scene did not pass sitting visibility QA: {scene}')
        return [dict(scene=scene, split=spec['split'], frames=spec['frames'],
                     data=folder.relative_to(ROOT).as_posix(), summary=read_json(folder / 'capture_summary.json'))]
    entries = read_json(DATA / 'manifest.json')['sequences']
    expected = {s['scene']: s['split'] for s in scenarios()}
    if len(expected) != len(entries) or {e['scene']: e['split'] for e in entries} != expected:
        raise ValueError('Unexpected sitting extension manifest')
    return entries


def observations(e, stage, predictor, model_hash):
    folder = OUT / e['scene']
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / ('detections.csv' if stage == 'detection' else 'pose_raw.jsonl')
    receipt = folder / f'{stage}_receipt.json'
    source = sha256(verify_file(e, 'video.mp4')) if stage == 'detection' else rgb_sequence_hash(e)
    inputs = dict(input_sha256=source, model_sha256=model_hash, source_sha256=sha256(ROOT/'challenge_visual.py'))
    if receipt.exists():
        cached = read_json(receipt)
        if cached['inputs'] != inputs or sha256(output) != cached['output_sha256']:
            raise ValueError(f'Invalid cached observations in {folder}')
    else:
        stats, observed, _ = (detection if stage == 'detection' else pose)(e, predictor, folder)
        if observed != source:
            raise ValueError('Input changed during inference')
        write_json(receipt, dict(inputs=inputs, stats=stats, output_sha256=sha256(output)))
    return output


def track(e, detections):
    from association_variants import cluster_sequence
    from challenge_replay import TRACK_FIELDS, write_rows
    from history_lidar_association import replay
    selection = read_json(HISTORY / 'train_selection.json')
    for path, expected in selection['sources'].items():
        if sha256(ROOT / path) != expected:
            raise ValueError(f'Frozen tracking source changed: {path}')
    meta = read_json(verify_file(e, 'metadata.json'))
    clusters = cluster_sequence(rows(verify_file(e, 'lidar.csv')), meta)
    det = defaultdict(list)
    for row in rows(detections):
        det[int(row['frame'])].append(tuple(float(row[k]) for k in ('confidence','x1','y1','x2','y2')))
    for group in GROUPS:
        weight = selection['lidar_weight'] if group == 'D-v2' else 0.
        records, stats, _, frames = replay((meta, det, clusters), selection['alpha'],
                                          selection['history_weight'], weight, selection['gate'])
        dst = OUT / e['scene'] / group
        path = dst / 'trajectories.csv'
        write_rows(path, TRACK_FIELDS, records)
        write_json(dst / 'tracking.json', dict(stats=stats, frames=frames, output_sha256=sha256(path),
                   selection_sha256=sha256(HISTORY / 'train_selection.json'), lidar_weight=weight))


def recover(e, raw_path, track_path, path, body):
    from recover_occluded_pose import full_matches, crop_candidate, valid_count, skeleton_box
    import cv2
    by_frame = defaultdict(list)
    for row in rows(track_path):
        box = np.array([float(row[k]) for k in ('x1','y1','x2','y2')])
        by_frame[int(row['frame'])].append((int(row['track_id']), box))
    tmp = path.with_suffix('.tmp')
    with raw_path.open(encoding='utf-8') as src, tmp.open('w', encoding='utf-8') as out:
        for line in src:
            raw = json.loads(line)
            frame = raw['frame']
            people = by_frame.get(frame, [])
            boxes = [box for _, box in people]
            matches = full_matches(boxes, raw)
            missing = [i for i in range(len(boxes)) if i not in matches or valid_count(*matches[i]) < 6]
            sources = {i: 'full' for i in matches}
            if missing:
                image = cv2.imread(str(scene_dir(e) / 'rgb' / f'{frame:04d}.png'))
                if image is None:
                    raise ValueError(f'Missing frame {frame} in {e["scene"]}')
            for i in sorted(missing, key=lambda j: -np.prod(boxes[j][2:] - boxes[j][:2])):
                others = [box for j, box in enumerate(boxes) if j != i]
                used = [skeleton_box(*p) for j, p in matches.items() if j != i and valid_count(*p) >= 6]
                candidate, _ = crop_candidate(body, image, boxes[i], others, used)
                if candidate is not None:
                    matches[i] = candidate
                    sources[i] = 'crop'
            for i, (tid, box) in enumerate(people):
                k, s = matches.get(i, (np.zeros((17, 2)), np.zeros(17)))
                s = np.where(np.isfinite(k).all(axis=1) & np.isfinite(s), s, 0.)
                k = np.where(np.isfinite(k), k, 0.)
                data = dict(frame=frame, raw_track_id=tid, box=box.tolist(), source=sources.get(i, 'missing'),
                            recovered=dict(keypoints=k.tolist(), scores=s.tolist(), valid_joints=valid_count(k,s)))
                out.write(json.dumps(data, allow_nan=False) + '\n')
    tmp.replace(path)


def pose_file(e, group):
    if e['scene'].startswith('challenge_'):
        scene = e['scene']
        src = HISTORY / 'replay' / ('V2_1080' if group == 'D-v2' else 'H') / scene / 'trajectories.csv'
        folder = OLD_POSE / scene
    else:
        folder = OUT / e['scene'] / group
        src = folder / 'trajectories.csv'
        # The same frame/ID/box tuples give identical crop and assignment inputs.
        primary = OUT / e['scene'] / 'D-v2'
        if group == 'H' and sha256(src) == sha256(primary / 'trajectories.csv'):
            folder = primary
    receipt = read_json(folder / 'receipt.json')
    path = folder / 'poses.jsonl'
    if sha256(src) != receipt['track_sha256'] or sha256(path) != receipt['output_sha256']:
        raise ValueError(f'Recovered pose does not correspond to {group} tracks in {e["scene"]}')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('tracking', 'pose'))
    parser.add_argument('--scene', choices=[s['scene'] for s in scenarios()])
    args = parser.parse_args()
    stage = args.stage
    base, _ = protocol()
    model_info = base['runtime']['models']['tracking' if stage == 'tracking' else 'pose']
    if sha256(Path(model_info['path'])) != model_info['sha256']:
        raise ValueError('Unexpected model weights')
    model = setup_detector() if stage == 'tracking' else setup_pose()
    for e in extension(args.scene):
        print(stage, e['scene'], flush=True)
        if stage == 'tracking':
            track(e, observations(e, 'detection', model, model_info['sha256']))
            continue
        model.pose_model.score_thr = .7
        raw = observations(e, 'pose', model, model_info['sha256'])
        model.pose_model.score_thr = .5
        for group in GROUPS:
            folder = OUT / e['scene'] / group
            tracks = folder / 'trajectories.csv'
            if sha256(tracks) != read_json(folder / 'tracking.json')['output_sha256']:
                raise ValueError('Tracking output changed')
            if group == 'H' and sha256(tracks) == sha256(OUT / e['scene'] / 'D-v2/trajectories.csv'):
                continue
            saved = folder / 'poses.jsonl'
            values = dict(track_sha256=sha256(tracks), pose_sha256=sha256(raw),
                          rgb_sha256=read_json(raw.parent / 'pose_receipt.json')['inputs']['input_sha256'],
                          model_sha256=model_info['sha256'], source_sha256=sha256(Path(__file__)),
                          roi_source_sha256=sha256(ROOT / 'recover_occluded_pose.py'))
            receipt = folder / 'receipt.json'
            if receipt.exists():
                if read_json(receipt) != dict(values, output_sha256=sha256(saved)):
                    raise ValueError(f'ROI receipt mismatch in {folder}')
                continue
            recover(e, raw, tracks, saved, model)
            write_json(receipt, dict(values, output_sha256=sha256(saved)))


if __name__ == '__main__':
    main()
