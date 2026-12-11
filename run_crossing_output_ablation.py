"""Development-only D-v3 comparisons for an output hold and a pose-window reset."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from baseline_eval_common import iou_matrix
from challenge_round2_common import ROOT, entries, gt_records, protocol, read_json, rows, sha256, verify_visual, visual_folder, write_json
from run_dual_pass_ablation import OUT as TRACK_REPLAY


OUT = ROOT / 'results/crossing_output_ablation'
GROUP = 'D-v3'
OVERLAP = 0.20
POSE_JUMP = 0.20
MIN_JOINTS = 6
HOLD_FRAMES = 3


def scenes():
    return [variants[360] for family, variants in entries().items() if 'crowded_crossing' in family]


def input_paths(entry, pose_sha):
    scene = entry['scene']
    replay_dir = TRACK_REPLAY / 'replay' / GROUP / scene
    tracks = replay_dir / 'trajectories.csv'
    report = read_json(TRACK_REPLAY / 'replay.json')
    record = next(r for r in report['scenes'] if r['scene'] == scene and r['group'] == GROUP)
    if record['split'] != entry['split'] or sha256(tracks) != record['track_sha256']:
        raise ValueError(f'D-v3 trajectory differs from development replay: {scene}')
    raw = visual_folder(entry['resolution_family']) / 'pose_raw.jsonl'
    raw_receipt = verify_visual(entry, 'pose')
    if raw_receipt['model_sha256'] != pose_sha:
        raise ValueError(f'RTMO weight mismatch: {scene}')
    expected = dict(track_sha256=record['track_sha256'], raw_sha256=sha256(raw), model_sha256=pose_sha)
    pose_dir = replay_dir if entry['split'] == 'validation' else OUT / 'poses' / scene
    return tracks, raw, pose_dir, expected


def prepare_poses():
    from challenge_visual import setup_pose
    from evaluate_dual_pass_action import CachedPose
    from prepare_masked_recovery import recover

    base, _ = protocol()
    model_info = base['runtime']['models']['pose']
    if sha256(Path(model_info['path'])) != model_info['sha256']:
        raise ValueError('RTMO weight checksum mismatch')
    body = None
    for entry in scenes():
        tracks, raw, pose_dir, expected = input_paths(entry, model_info['sha256'])
        target = pose_dir / 'poses.jsonl'
        receipt = pose_dir / 'pose_receipt.json'
        if receipt.exists() or entry['split'] == 'validation':
            verify_pose(target, receipt, expected)
            print('Reused pose', entry['scene'], flush=True)
            continue
        if body is None:
            body = setup_pose()
            body.pose_model.score_thr = .5
        pose_dir.mkdir(parents=True, exist_ok=True)
        recover(entry, raw, tracks, target, CachedPose(body))
        write_json(receipt, dict(**expected, pose_sha256=sha256(target)))
        print('Prepared pose', entry['scene'], flush=True)


def verify_pose(target, receipt, expected):
    if read_json(receipt) != dict(**expected, pose_sha256=sha256(target)):
        raise ValueError(f'D-v3 pose provenance mismatch: {target}')


def hold_predictions(tracks, joints, predictions):
    """Suppress a prediction at a crowded, unreliable pose and for two more frames."""
    hold_until = {}
    decisions = []
    for frame, people in sorted(tracks.items()):
        boxes = [person['box'] for person in people]
        overlaps = iou_matrix(boxes, boxes)
        np.fill_diagonal(overlaps, 0)
        for index, person in enumerate(people):
            tid = person['track_id']
            key = (frame, tid)
            overlap = float(overlaps[index].max())
            pose = joints[tid][frame]
            valid = pose[:, 3] == 1
            previous = joints[tid].get(frame - 1)
            jump = None
            if previous is not None:
                shared = valid & (previous[:, 3] == 1)
                if shared.sum() >= MIN_JOINTS:
                    jump = float(np.median(np.linalg.norm(pose[shared, :2] - previous[shared, :2], axis=1)))
            reason = None
            if overlap >= OVERLAP:
                if valid.sum() < MIN_JOINTS:
                    reason = 'overlap_insufficient_joints'
                elif jump is not None and jump >= POSE_JUMP:
                    reason = 'overlap_pose_jump'
            if reason:
                hold_until[tid] = frame + HOLD_FRAMES - 1
            suppressed = key in predictions and frame <= hold_until.get(tid, 0)
            if reason or suppressed:
                decisions.append(dict(frame=frame, track_id=tid, overlap=overlap, valid_joints=int(valid.sum()),
                                      median_normalized_jump=jump, trigger=reason, suppressed=suppressed))
    blocked = {(r['frame'], r['track_id']) for r in decisions if r['suppressed']}
    return {key: value for key, value in predictions.items() if key not in blocked}, blocked, decisions


def predict_segments(entry, segments, model, device):
    import evaluate_masked_recovery as inference

    with patch.object(inference, 'inputs', return_value=segments):
        _, predictions, missing = inference.predict(entry, GROUP, {'reference': model}, device)
    labels = {(frame, tid): value for (frame, (tid, _)), value in predictions['reference'].items()}
    abstentions = {(frame, tid): reason for (frame, (tid, _)), reason in missing.items()}
    return labels, abstentions


def evaluate(include_reset=False):
    import torch
    import evaluate_baseline_action as scorer
    import evaluate_masked_recovery as inference
    import masked_recovery_windows as windows
    from masked_gcn_tcn import ReferenceGCNTCN
    from prepare_masked_recovery import OUT as RECOVERY

    variants = ('A', 'B', 'C') if include_reset else ('A', 'B')
    output = OUT / 'abc' if include_reset else OUT
    prior = read_json(OUT / 'summary.json') if include_reset else None
    if include_reset:
        import crossing_window_reset as reset
    events = defaultdict(list)
    switch_counts = defaultdict(int)
    diagnostic_events = defaultdict(list)
    base, _ = protocol()
    pose_sha = base['runtime']['models']['pose']['sha256']
    checkpoint = RECOVERY / 'models/reference/best.pth'
    checkpoint_sha = sha256(checkpoint)
    if checkpoint_sha != read_json(checkpoint.parent / 'metrics.json')['checkpoint_sha256']:
        raise ValueError('Reference classifier checksum mismatch')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ReferenceGCNTCN().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)['state_dict'])
    model.eval()
    totals = defaultdict(list)
    unmatched = defaultdict(list)
    for entry in scenes():
        scene = entry['scene']
        tracks_file, _, pose_dir, expected = input_paths(entry, pose_sha)
        pose_file = pose_dir / 'poses.jsonl'
        verify_pose(pose_file, pose_dir / 'pose_receipt.json', expected)
        with patch.object(windows, 'pose_file', return_value=pose_file):
            shared_inputs = windows.inputs(entry, GROUP)
        tracks, _, joints = shared_inputs
        track_rows = [(int(r['frame']), int(r['track_id']), *(float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')))
                      for r in rows(tracks_file)]
        pose_rows = [(frame, t['track_id'], *t['box']) for frame, people in tracks.items() for t in people]
        if sorted(track_rows) != sorted(pose_rows):
            raise ValueError(f'Trajectory and pose boxes differ: {scene}')
        with patch.object(inference, 'inputs', return_value=shared_inputs):
            _, predictions, abstentions = inference.predict(entry, GROUP, {'reference': model}, device)
        a = predictions['reference']
        b, blocked, decisions = hold_predictions(tracks, joints, a)
        if a.keys() - b.keys() != blocked or any(a.get(key) != value for key, value in b.items()):
            raise ValueError(f'Output hold changed a retained prediction: {scene}')
        comparisons = [('A', a, abstentions),
                       ('B', b, {**abstentions, **dict.fromkeys(blocked, 'association_hold')})]
        if include_reset:
            resets = reset.find_resets(tracks, joints, OVERLAP, POSE_JUMP, MIN_JOINTS)
            segments = reset.segmented_inputs(shared_inputs, resets)
            c, c_missing = predict_segments(entry, segments, model, device)
            # Any eligible new window carries exactly the corresponding original tensor.
            if any(a.get(key) != value for key, value in c.items()):
                raise ValueError(f'Rebuilt history changed a prediction over an identical window: {scene}')
            for r in resets:
                if any((f, r['track_id']) in c for f in range(r['frame'], r['frame'] + reset.WINDOW_FRAMES - 1)):
                    raise ValueError(f'A C window retained pre-reset observations: {scene}')
            comparisons.append(('C', c, c_missing))
        ground_truth = gt_records(entry)
        scene_results = {}
        for variant, preds, missing in comparisons:
            with patch.object(scorer, 'read_gt', return_value=ground_truth):
                audit, extra = scorer.evaluate_scene(scene, entry['frames'], tracks, preds, missing, base)
            if variant == 'A' and entry['split'] == 'validation':
                recorded = rows(pose_dir / 'action_audit.csv')
                if [{k: str(v) for k, v in r.items()} for r in audit] != recorded:
                    raise ValueError('Normal output differs from existing validation audit')
            scene_results[variant] = scorer.summarize(audit, extra)
            for subset in (entry['split'], 'development'):
                totals[subset, variant].extend(audit)
                unmatched[subset, variant].extend(extra)
            if variant == 'C':
                matched, switches = reset.truth_switches(tracks, ground_truth, base['tracking_iou'])
                review, missed = reset.audit_resets(resets, switches, matched, preds, audit, entry['frames'])
                for subset in (entry['split'], 'development'):
                    events[subset].extend(review)
                    switch_counts[subset] += len(switches)
        report = dict(scene=scene, split=entry['split'], results=scene_results,
                      shared_inputs={**expected, 'pose_sha256': sha256(pose_file)}, blocked_outputs=len(blocked),
                      hold_events=decisions)
        if include_reset:
            # This intervention uses ground truth only to diagnose window recovery.
            # Its outputs do not enter the A/B/C comparison.
            known_resets = [dict(track_id=s['track_id'], frame=s['confirmed_frame']) for s in switches]
            diagnostic_segments = reset.segmented_inputs(shared_inputs, known_resets)
            diagnostic_preds, diagnostic_missing = predict_segments(entry, diagnostic_segments, model, device)
            with patch.object(scorer, 'read_gt', return_value=ground_truth):
                diagnostic_audit, _ = scorer.evaluate_scene(scene, entry['frames'], tracks, diagnostic_preds,
                                                             diagnostic_missing, base)
            diagnostic, diagnostic_missed = reset.audit_resets(known_resets, switches, matched, diagnostic_preds,
                                                               diagnostic_audit, entry['frames'])
            if diagnostic_missed:
                raise ValueError(f'Confirmed switch did not match diagnostic reset: {scene}')
            for subset in (entry['split'], 'development'):
                diagnostic_events[subset].extend(diagnostic)
            report.update(reset_events=review, ground_truth_switches=switches, missed_switches=missed,
                          reset_summary=reset.summarize_events(review, len(switches)),
                          annotated_switch_diagnostic=diagnostic)
            print('Window resets', scene, len(review), flush=True)
        write_json(output / 'audits' / f'{scene}.json', report)
        print('Scored', scene, 'suppressed outputs', len(blocked), flush=True)
    summary = {subset: {variant: scorer.summarize(totals[subset, variant], unmatched[subset, variant])
                        for variant in variants} for subset in ('train', 'validation', 'development')}
    report = dict(scope='development only', checkpoint_sha256=checkpoint_sha,
                  parameters=dict(overlap=OVERLAP, pose_jump=POSE_JUMP, minimum_joints=MIN_JOINTS, hold_frames=HOLD_FRAMES),
                  results=summary)
    if include_reset:
        if prior['checkpoint_sha256'] != checkpoint_sha or any(
            summary[subset][v] != prior['results'][subset][v] for subset in summary for v in ('A', 'B')
        ):
            raise ValueError('A/B results differ from the previous development comparison')
        report['parameters'].update(reset_window_frames=reset.WINDOW_FRAMES, reset_persistence=reset.PERSISTENCE,
                                    recent_overlap_frames=reset.RECENT_OVERLAP, max_anchor_age=reset.MAX_ANCHOR_AGE,
                                    event_tolerance=reset.EVENT_TOLERANCE)
        report['reset_events'] = {subset: reset.summarize_events(events[subset], switch_counts[subset])
                                  for subset in summary}
        report['annotated_switch_diagnostic'] = {
            subset: reset.summarize_events(diagnostic_events[subset], switch_counts[subset])['recovery_all']
            for subset in summary
        }
    write_json(output / 'summary.json', report)
    for subset, values in summary.items():
        for variant, scores in values.items():
            print(subset, variant, 'joint', scores['identity_consistent_correct_rate_all_eligible'],
                  'wrong owner', scores['wrong_person_attribution_rate'], 'coverage', scores['action_coverage'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('pose', 'evaluate', 'evaluate-abc'))
    args = parser.parse_args()
    {'pose': prepare_poses, 'evaluate': evaluate, 'evaluate-abc': lambda: evaluate(include_reset=True)}[args.stage]()
