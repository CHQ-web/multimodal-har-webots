"""Causal pose-window reset and post-hoc identity-switch event scoring."""

from collections import defaultdict

import numpy as np

from baseline_eval_common import geometric_matches, iou_matrix


WINDOW_FRAMES = 32
PERSISTENCE = 3
RECENT_OVERLAP = 6
MAX_ANCHOR_AGE = 24
EVENT_TOLERANCE = 8


def find_resets(tracks, joints, overlap_threshold, pose_jump_threshold, minimum_joints):
    """Use a reliable pre-overlap pose as the reference for a persistent jump."""
    anchors = {}
    last_overlap = {}
    streaks = {}
    resets = []
    for frame, people in sorted(tracks.items()):
        boxes = [person['box'] for person in people]
        ious = iou_matrix(boxes, boxes)
        np.fill_diagonal(ious, 0)
        for index, person in enumerate(people):
            tid = person['track_id']
            pose = joints[tid][frame]
            valid = pose[:, 3] == 1
            overlap = float(ious[index].max())
            if overlap >= overlap_threshold:
                last_overlap[tid] = frame
            crowded = tid in last_overlap and frame - last_overlap[tid] <= RECENT_OVERLAP
            if not crowded:
                streaks.pop(tid, None)
                if valid.sum() >= minimum_joints:
                    anchors[tid] = (frame, pose)
                continue
            anchor = anchors.get(tid)
            if anchor is None or frame - anchor[0] > MAX_ANCHOR_AGE:
                streaks.pop(tid, None)
                continue
            shared = valid & (anchor[1][:, 3] == 1)
            if shared.sum() < minimum_joints:
                streaks.pop(tid, None)
                continue
            jump = float(np.median(np.linalg.norm(pose[shared, :2] - anchor[1][shared, :2], axis=1)))
            if jump < pose_jump_threshold:
                streaks.pop(tid, None)
                continue
            previous_frame, count = streaks.get(tid, (0, 0))
            count = count + 1 if previous_frame == frame - 1 else 1
            streaks[tid] = frame, count
            if count == PERSISTENCE:
                resets.append(dict(frame=frame, track_id=tid, anchor_frame=anchor[0], overlap=overlap,
                                   median_normalized_jump=jump, shared_joints=int(shared.sum())))
                # A new reset needs its own reliable pre-overlap observation.
                anchors.pop(tid)
                streaks.pop(tid)
    return resets


def segmented_inputs(shared_inputs, resets):
    """Keep original observations but put them into separate causal pose histories."""
    tracks, boxes, joints = shared_inputs
    boundaries = defaultdict(set)
    for reset in resets:
        boundaries[reset['track_id']].add(reset['frame'])
    segmented_boxes = defaultdict(dict)
    segmented_joints = defaultdict(dict)
    for tid, observations in boxes.items():
        epoch = 0
        for frame, box in sorted(observations.items()):
            if frame in boundaries[tid]:
                epoch += 1
            key = (tid, epoch)
            segmented_boxes[key][frame] = box
            segmented_joints[key][frame] = joints[tid][frame]
    return tracks, segmented_boxes, segmented_joints


def truth_switches(tracks, ground_truth, threshold):
    """Match boxes for diagnosis and confirm a new person after three matched frames."""
    matched = {}
    runs = {}
    stable = {}
    switches = []
    for frame, people in sorted(tracks.items()):
        gt = ground_truth.get(frame, [])
        for gi, ti, _ in geometric_matches(gt, people, threshold):
            tid = people[ti]['track_id']
            person = gt[gi]['person_id']
            matched[frame, tid] = person
            prev_frame, prev_person, count = runs.get(tid, (0, None, 0))
            count = count + 1 if prev_frame == frame - 1 and prev_person == person else 1
            runs[tid] = frame, person, count
            if count == PERSISTENCE and stable.get(tid) != person:
                if tid in stable:
                    switches.append(dict(track_id=tid, onset_frame=frame - PERSISTENCE + 1,
                                         confirmed_frame=frame, before=stable[tid], after=person))
                stable[tid] = person
    return matched, switches


def audit_resets(resets, switches, matched, predictions, action_audit, scene_end):
    """Match trigger events one-to-one and score the first output of each new epoch."""
    remaining = list(switches)
    action_rows = {(r['frame'], r['track_id']): r for r in action_audit if r['track_id'] != ''}
    reset_frames = defaultdict(list)
    for r in resets:
        reset_frames[r['track_id']].append(r['frame'])
    report = []
    for r in resets:
        frame, tid = r['frame'], r['track_id']
        candidates = [s for s in remaining if s['track_id'] == tid
                      and 0 <= frame - s['onset_frame'] <= EVENT_TOLERANCE
                      and matched.get((frame, tid)) == s['after']]
        truth = min(candidates, key=lambda s: frame - s['onset_frame']) if candidates else None
        if truth:
            remaining.remove(truth)
        next_reset = min((f for f in reset_frames[tid] if f > frame), default=float('inf'))
        last_available = min(next_reset - 1, scene_end)
        full_window_possible = last_available - frame + 1 >= WINDOW_FRAMES
        first = min((f for f, t in predictions if t == tid and frame <= f < next_reset), default=None)
        row = action_rows.get((first, tid))
        scored = row is not None and row['status'] == 'matched_action'
        report.append(dict(**r, matched_switch=truth, first_output_frame=first,
                           delay_frames=None if first is None else first - frame,
                           full_window_possible=full_window_possible,
                           first_output_evaluable=scored,
                           first_output_class_correct=bool(row['correct']) if scored else None,
                           first_output_joint_correct=bool(row['correct'] and not row['wrong_person']) if scored else None))
    return report, remaining


def summarize_events(events, total_switches):
    genuine = [event for event in events if event['matched_switch'] is not None]

    def recovery(selected):
        delays = [e['delay_frames'] for e in selected if e['delay_frames'] is not None]
        return dict(events=len(selected), resumed=len(delays), evaluated=sum(e['first_output_evaluable'] for e in selected),
                    full_window_possible=sum(e['full_window_possible'] for e in selected),
                    class_correct=sum(e['first_output_class_correct'] is True for e in selected),
                    joint_correct=sum(e['first_output_joint_correct'] is True for e in selected),
                    median_delay_frames=float(np.median(delays)) if delays else None)

    return dict(triggers=len(events), true_triggers=len(genuine), false_triggers=len(events) - len(genuine),
                truth_switches=total_switches, missed_switches=total_switches - len(genuine),
                trigger_precision=len(genuine) / len(events) if events else None,
                trigger_recall=len(genuine) / total_switches if total_switches else None,
                recovery_all=recovery(events), recovery_true_triggers=recovery(genuine))
