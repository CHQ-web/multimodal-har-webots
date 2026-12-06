"""Shared recovered-pose window construction for training and causal inference."""
import json
from collections import Counter, defaultdict

import numpy as np

from baseline_eval_common import geometric_matches
from causal_occlusion_recovery import make_window, normalize_pose
from challenge_round2_common import ROOT, entries, gt_records, read_json, sha256, write_json
from prepare_masked_recovery import OUT, extension, pose_file


def development():
    return [v[360] for v in entries().values()] + extension()


def inputs(e, group):
    tracks = defaultdict(list)
    boxes, joints = defaultdict(dict), defaultdict(dict)
    with pose_file(e, group).open(encoding='utf-8') as f:
        for line in f:
            rec = json.loads(line)
            frame, tid = rec['frame'], rec['raw_track_id']
            b = np.asarray(rec['box'], dtype=float)
            if frame in boxes[tid]:
                raise ValueError('Duplicate observation')
            boxes[tid][frame] = b
            joints[tid][frame] = normalize_pose(b, rec, 'recovered')
            tracks[frame].append({'track_id': tid, 'box': b})
    return tracks, boxes, joints


def window(boxes, joints, end):
    result, reason = make_window(boxes, joints, end, gap_max=3, max_missing=6, min_pose_frames=16)
    if reason:
        return None, reason
    x, motion, _ = result
    observed = np.asarray([f in boxes for f in range(end - 31, end + 1)], dtype=np.float32)
    return (x, np.column_stack((motion, observed))), None


def build():
    original = ROOT / 'results/training_dataset_expanded_v2'
    orig_summary = read_json(original / 'dataset_summary.json')
    summary = {}
    sources = {}
    families = development()
    if len({e['scene'] for e in families}) != len(families):
        raise ValueError('Repeated scene in development split')
    for split, stride in [('train', 8), ('validation', 16)]:
        path = original / f'{split}_dataset.npz'
        if sha256(path) != orig_summary['splits'][split]['sha256']:
            raise ValueError('Original dataset checksum mismatch')
        with np.load(path, allow_pickle=False) as d:
            original_rows = np.char.startswith(d['scene_ids'], f'webots_{split}_')
            xs = list(d['X'][original_rows])
            ms = [np.column_stack((m, np.ones(32, np.float32))) for m in d['motion'][original_rows]]
            ys = list(d['y'][original_rows])
            names = list(d['scene_ids'][original_rows])
            tids = list(d['track_ids'][original_rows])
            ends = list(d['end_frames'][original_rows])
        stats = {}
        for e in (item for item in families if item['split'] == split):
            name = e['scene']
            tracks, boxes, joints = inputs(e, 'D-v2')
            gt = gt_records(e)
            sources[name] = {'poses': sha256(pose_file(e, 'D-v2')), 'gt': e['summary']['sha256']['ground_truth.csv']}
            labels = {}
            for frame, tr in tracks.items():
                people = gt.get(frame, [])
                for i, j, _ in geometric_matches(people, tr, .5):
                    labels[frame, tr[j]['track_id']] = (people[i]['person_id'], people[i]['label'])
            reasons = Counter()
            counts = [0, 0, 0]
            for tid, bs in boxes.items():
                for end in range(min(bs) + 31, max(bs) + 1, stride):
                    features, reason = window(bs, joints[tid], end)
                    if reason:
                        reasons[reason] += 1
                        continue
                    votes = [labels[f, tid] for f in range(end - 31, end + 1) if (f, tid) in labels]
                    if len(votes) < 24 or (end, tid) not in labels or len(set(votes)) != 1:
                        reasons['insufficient_or_mixed_labels'] += 1
                        continue
                    x, m = features
                    y = votes[0][1]
                    xs.append(x); ms.append(m); ys.append(y)
                    names.append(name); tids.append(tid); ends.append(end)
                    counts[y] += 1
            stats[name] = {'windows_by_class': counts, 'rejected': dict(reasons)}
        if not any(s['windows_by_class'][2] for k,s in stats.items() if k.startswith('recovery_')):
            raise ValueError(f'No usable new sitting window in {split}')
        dst = OUT / f'{split}.npz'
        temp = OUT / f'{split}.tmp.npz'
        np.savez_compressed(temp, X=np.stack(xs), motion=np.stack(ms), y=np.asarray(ys,np.int64),
                            scene=np.asarray(names), track=np.asarray(tids), end=np.asarray(ends))
        temp.replace(dst)
        summary[split] = dict(samples=len(ys), by_class=np.bincount(ys, minlength=3).tolist(),
                              original_windows_sha256=orig_summary['splits'][split]['sha256'],
                              with_box_gap=sum(int(np.min(m[:,4]) == 0) for m in ms),
                              scenes=stats, sha256=sha256(dst))
        print(split, summary[split]['by_class'], flush=True)
    write_json(OUT / 'windows.json', dict(splits=summary, sources=sources, test_used=False,
               window_frames=32, minimum_adequate_pose_frames=16, minimum_label_frames=24,
               max_consecutive_gap=3, max_total_gap=6, stride_train=8, stride_validation=16,
               builder_sha256=sha256(ROOT / 'masked_recovery_windows.py')))


if __name__ == '__main__':
    build()
