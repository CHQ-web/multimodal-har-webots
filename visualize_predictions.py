"""Render frozen predictions without running inference or modifying test artifacts."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / 'results' / 'final_heldout'
OUTPUT = ROOT / 'results' / 'prediction_visualization'
GROUPS = ('A', 'D-v3')
CLASSES = ('Walking', 'Standing', 'Sitting')
EDGES = ((0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6), (5, 6),
         (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16))
PALETTE = ((87, 225, 105), (255, 172, 65), (76, 213, 255),
           (230, 112, 255), (255, 237, 81), (120, 170, 255))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_artifact(folder, stage, filename, protocol_hash):
    receipt = read_json(folder / f'{stage}_receipt.json')
    path = folder / filename
    digest = sha256(path)
    if (receipt['inputs']['protocol_sha256'] != protocol_hash
            or receipt['outputs'][filename] != digest):
        raise ValueError(f'Frozen artifact mismatch: {path}')
    return path, digest


def load_predictions(scene, group, protocol_hash):
    folder = FROZEN / 'replay' / group / scene
    tracks_file, track_hash = verify_artifact(folder, 'tracking', 'trajectories.csv', protocol_hash)
    poses_file, pose_hash = verify_artifact(folder, 'recovery', 'poses.jsonl', protocol_hash)
    action_file, action_hash = verify_artifact(folder, 'action', 'action_predictions.json', protocol_hash)
    if (read_json(folder / 'recovery_receipt.json')['inputs']['track_sha256'] != track_hash
            or read_json(folder / 'action_receipt.json')['inputs']['pose_sha256'] != pose_hash):
        raise ValueError(f'Mismatched prediction lineage: {folder}')

    tracks = defaultdict(list)
    keys = set()
    with tracks_file.open(newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            frame, tid = int(row['frame']), int(row['track_id'])
            key = (frame, tid)
            if key in keys:
                raise ValueError(f'Duplicate track: {key}')
            keys.add(key)
            tracks[frame].append((tid, tuple(round(float(row[k])) for k in ('x1', 'y1', 'x2', 'y2'))))
    poses = {}
    with poses_file.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            key = (row['frame'], row['raw_track_id'])
            if key not in keys or key in poses:
                raise ValueError(f'Unexpected pose key: {key}')
            poses[key] = row
    action = read_json(action_file)
    labels = {(p['frame'], p['track_id']): CLASSES[p['label']] for p in action['predictions']}
    abstentions = {(p['frame'], p['track_id']): p['reason'] for p in action['abstentions']}
    if not set(labels).issubset(keys) or not set(abstentions).issubset(keys) or set(labels) & set(abstentions):
        raise ValueError(f'Unexpected action key: {folder}')
    return tracks, poses, labels, abstentions, dict(trajectories=track_hash, poses=pose_hash, actions=action_hash)


def text_box(image, text, x, y, color, scale=0.53, occupied=None):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), base = cv2.getTextSize(text, font, scale, 1)
    x = max(2, min(int(x), image.shape[1] - w - 12))
    clamp_y = lambda v: max(h + 6, min(int(v), image.shape[0] - base - 6))
    y = clamp_y(y)
    if occupied is not None:
        for offset in (0, -24, 24, -48, 48, -72, 72, -96, 96, -120, 120):
            candidate = clamp_y(y + offset)
            bounds = (x - 2, candidate - h - 5, x + w + 6, candidate + base + 4)
            if not any(bounds[0] < b[2] and bounds[2] > b[0] and bounds[1] < b[3] and bounds[3] > b[1]
                       for b in occupied):
                y = candidate
                break
        occupied.append((x - 2, y - h - 5, x + w + 6, y + base + 4))
    cv2.rectangle(image, (x - 2, y - h - 5), (x + w + 6, y + base + 4), (24, 24, 24), -1)
    cv2.putText(image, text, (x + 2, y), font, scale, color, 1, cv2.LINE_AA)


def render(image, data, group, frame, total):
    out = image.copy()
    tracks, poses, labels, abstentions, _ = data
    annotations = []
    for tid, (x1, y1, x2, y2) in tracks.get(frame, []):
        key = (frame, tid)
        color = PALETTE[tid % len(PALETTE)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        pose = poses.get(key)
        source = 'missing'
        if pose:
            source = pose['source']
            recovered = pose['recovered']
            points = np.asarray(recovered['keypoints'], dtype=float)
            scores = np.asarray(recovered['scores'], dtype=float)
            if points.shape != (17, 2) or scores.shape != (17,):
                raise ValueError(f'Unexpected skeleton shape: {key}')
            valid = (scores >= 0.3) & np.isfinite(points).all(axis=1)
            for a, b in EDGES:
                if valid[a] and valid[b]:
                    cv2.line(out, tuple(points[a].astype(int)), tuple(points[b].astype(int)), color, 2, cv2.LINE_AA)
            for j in np.flatnonzero(valid):
                cv2.circle(out, tuple(points[j].astype(int)), 4, color, -1, cv2.LINE_AA)
        label = labels.get(key, 'No prediction')
        if key in abstentions:
            status = 'abstained'
        else:
            status = 'waiting' if key not in labels else 'predicted'
        pose_name = {'full': 'full-frame', 'crop': 'ROI fallback', 'missing': 'missing'}.get(source, source)
        annotations.append((tid, label, pose_name, status, x1, y1, y2, color))
    occupied = []
    text_box(out, f'{group} | Frame {frame:04d}/{total:04d} | Frozen predictions', 12, 27,
             (255, 255, 255), 0.65, occupied)
    text_box(out, 'Track IDs are local to this method; missing actions are not imputed.', 12, out.shape[0] - 12,
             (240, 240, 240), 0.46, occupied)
    for tid, label, _, _, x1, y1, _, color in annotations:
        text_box(out, f'ID {tid} | {label}', x1, y1 - 9, color, occupied=occupied)
    for tid, _, pose_name, status, x1, _, y2, color in annotations:
        text_box(out, f'ID {tid} pose: {pose_name} | {status}', x1, y2 + 19, color, 0.43, occupied)
    return out


def open_writer(path, fps, size, stack):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    stack.callback(writer.release)
    if not writer.isOpened():
        raise RuntimeError(f'Cannot initialize video writer: {path}')
    return writer


def verify_video(path, expected_frames, size, fps):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.1:
            raise ValueError(f'Unreadable video or wrong FPS: {path}')
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1::-1] != size:
                raise ValueError(f'Wrong video size: {path}')
            count += 1
        if count != expected_frames:
            raise ValueError(f'Wrong video frame count: {path} ({count})')
    finally:
        cap.release()


def render_scene(entry, groups, protocol_hash, output, snapshot):
    scene = entry['scene']
    data_dir = ROOT / entry['data']
    metadata_path = data_dir / 'metadata.json'
    if sha256(metadata_path) != entry['summary']['sha256']['metadata.json']:
        raise ValueError(f'Changed scene metadata: {scene}')
    meta = read_json(metadata_path)
    width, height, fps = meta['width'], meta['height'], meta['fps']
    total = entry['frames']
    snap = min(snapshot, total)
    sources = {g: load_predictions(scene, g, protocol_hash) for g in groups}
    video_paths = {g: output / g / scene / 'prediction.mp4' for g in groups}
    if len(groups) == 2:
        video_paths['comparison'] = output / 'comparison' / scene / 'prediction.mp4'
    sizes = {g: (width * 2 if g == 'comparison' else width, height) for g in video_paths}
    digest = hashlib.sha256()
    with ExitStack() as stack:
        writers = {g: open_writer(p, fps, sizes[g], stack) for g, p in video_paths.items()}
        for frame in range(1, total + 1):
            path = data_dir / 'rgb' / f'{frame:04d}.png'
            raw = path.read_bytes()
            digest.update(hashlib.sha256(raw).hexdigest().encode('ascii'))
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[1::-1] != (width, height):
                raise ValueError(f'Invalid RGB frame: {path}')
            panels = {g: render(image, sources[g], g, frame, total) for g in groups}
            if 'comparison' in writers:
                panels['comparison'] = np.hstack([panels[g] for g in groups])
            for g, panel in panels.items():
                writers[g].write(panel)
                if frame == snap:
                    target = video_paths[g].parent / f'frame_{snap:04d}.png'
                    if not cv2.imwrite(str(target), panel):
                        raise RuntimeError(f'Cannot save snapshot: {target}')
    if digest.hexdigest() != entry['rgb_sha256']:
        raise ValueError(f'Changed RGB sequence: {scene}')
    for g, path in video_paths.items():
        verify_video(path, total, sizes[g], fps)
    print(f'Verified {scene}: {len(video_paths)} videos x {total} frames', flush=True)
    return dict(scene=scene, frames=total, playback_fps=fps, snapshot_frame=snap,
                source_hashes={g: sources[g][-1] for g in groups},
                videos={g: dict(path=str(p.relative_to(output)), sha256=sha256(p), size=sizes[g])
                        for g, p in video_paths.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', action='append', help='Restrict rendering to a named frozen scene (repeatable)')
    parser.add_argument('--group', action='append', choices=GROUPS, help='Select method (default: both A and D-v3)')
    parser.add_argument('--snapshot', type=int, default=64, help='Snapshot frame (default: 64)')
    args = parser.parse_args()
    if args.snapshot < 1:
        parser.error('--snapshot must be positive')
    groups = tuple(g for g in GROUPS if not args.group or g in args.group)
    manifest = read_json(FROZEN / 'manifest.json')
    completed = read_json(FROZEN / 'completed.json')
    protocol_hash = sha256(ROOT / 'final_heldout_protocol.json')
    if protocol_hash != manifest['protocol_sha256'] or protocol_hash != completed['protocol_sha256']:
        raise ValueError('Frozen protocol checksum mismatch')
    for filename, field in [('comparison.csv', 'comparison_sha256'), ('tracking_metrics.json', 'tracking_sha256'),
                            ('action_metrics.json', 'action_sha256')]:
        if sha256(FROZEN / filename) != completed[field]:
            raise ValueError(f'Scoring artifact mismatch: {filename}')
    entries = manifest['sequences']
    if args.scene and not set(args.scene).issubset({e['scene'] for e in entries}):
        parser.error('Unknown frozen scene')
    output = OUTPUT / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    summaries = [render_scene(e, groups, protocol_hash, output, args.snapshot) for e in entries
                 if not args.scene or e['scene'] in args.scene]
    report = dict(protocol_sha256=protocol_hash, groups=groups, scenes=summaries,
                  purpose='Offline visualization of frozen test predictions; no new inference. Playback FPS is not processing FPS.')
    (output / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Completed: {output}', flush=True)


if __name__ == '__main__':
    main()
