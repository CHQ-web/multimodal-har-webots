"""Evaluate the frozen GCN-TCN on causal, predicted-track test windows.

Ground truth is read only after inference. Missing observations are counted
in coverage and coverage-aware class recall; no identity-based filtering is
allowed at test time.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from baseline_eval_common import DATA, RESULTS, EVALUATION, PROTOCOL, load_frozen_test, read_tracks, read_gt, rows, geometric_matches, sha256
from baseline_model import GCN_TCN
from train_gcn_tcn import classification_metrics


CLASSES = ("Walking", "Standing", "Sitting")


def infer_scene(scene, frames, model, protocol, device, result_root=RESULTS):
    """Construct rolling windows exclusively from estimated tracks and joints."""
    meta = json.loads((DATA / scene / "metadata.json").read_text(encoding="utf-8"))
    width, height = meta["width"], meta["height"]
    tracks_by_frame = read_tracks(scene, result_root)
    boxes = defaultdict(dict)
    for frame, tracks in tracks_by_frame.items():
        for track in tracks:
            boxes[track["track_id"]][frame] = track["box"]
    joints = {tid: {frame: np.zeros((17, 4), dtype=np.float32) for frame in track} for tid, track in boxes.items()}
    for row in rows(result_root / scene / "association/keypoints.csv"):
        tid, frame, jid = int(row["track_id"]), int(row["frame"]), int(row["joint_id"])
        if row["valid"] != "1":
            continue
        b = boxes[tid][frame]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        scale = max(b[3] - b[1], 1.0)
        joints[tid][frame][jid] = [(float(row["x"]) - cx) / scale, (float(row["y"]) - cy) / scale,
                                   float(row["confidence"]), 1.0]
    window_size = protocol["action_window_frames"]
    keys, x_samples, motion_samples = [], [], []
    abstentions = {}
    for tid, track in boxes.items():
        for end in sorted(track):
            if end < window_size:
                continue
            indices = list(range(end - window_size + 1, end + 1))
            if not all(i in track for i in indices):
                abstentions[(end, tid)] = "insufficient_contiguous_track_history"
                continue
            x = np.stack([joints[tid][i] for i in indices])
            enough_joints = x[:, :, 3].sum(axis=1) >= protocol["minimum_valid_joints"]
            if enough_joints.sum() < protocol["minimum_valid_pose_frames"]:
                abstentions[(end, tid)] = "insufficient_pose_coverage"
                continue
            b = np.array([track[i] for i in indices], dtype=np.float32)
            cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
            motion = np.stack([np.diff(cx, prepend=cx[0]) / width, np.diff(cy, prepend=cy[0]) / height,
                               (b[:, 2] - b[:, 0]) / width, (b[:, 3] - b[:, 1]) / height], axis=1)
            keys.append((end, tid)); x_samples.append(x); motion_samples.append(motion.astype(np.float32))

    predictions = {}
    with torch.no_grad():
        for i in range(0, len(keys), 64):
            x = torch.from_numpy(np.stack(x_samples[i:i+64])).to(device)
            motion = torch.from_numpy(np.stack(motion_samples[i:i+64])).to(device)
            probs = model(x, motion).softmax(dim=1).cpu().numpy()
            for key, prob in zip(keys[i:i+64], probs):
                predictions[key] = {"label": int(prob.argmax()), "probabilities": [float(p) for p in prob]}
    return tracks_by_frame, predictions, abstentions


def evaluate_scene(scene, frames, tracks, predictions, abstentions, protocol):
    # This is evaluation-only matching, never used to construct model inputs.
    gt_by_frame = read_gt(scene)
    owners = {}
    audit, unmatched_predictions = [], []
    for frame in range(1, frames + 1):
        gt, tr = gt_by_frame.get(frame, []), tracks.get(frame, [])
        matches = geometric_matches(gt, tr, protocol["tracking_iou"])
        by_gt = {}
        used_tracks = set()
        for i, j, iou in matches:
            track_id, gt_id = tr[j]["track_id"], gt[i]["person_id"]
            owners.setdefault(track_id, gt_id)
            by_gt[i] = (track_id, iou)
            used_tracks.add(track_id)
        if frame < protocol["action_window_frames"]:
            continue
        for i, g in enumerate(gt):
            row = {"scene": scene, "frame": frame, "gt_person_id": g["person_id"], "gt_label": g["label"],
                   "track_id": "", "owner_id": "", "iou": "", "predicted_label": "",
                   "wrong_person": "", "correct": "", "status": "no_matched_track"}
            if i in by_gt:
                tid, iou = by_gt[i]
                row.update(track_id=tid, owner_id=owners[tid], iou=iou)
                key = (frame, tid)
                if key not in predictions:
                    row["status"] = abstentions.get(key, "no_action_prediction")
                else:
                    prediction = predictions[key]["label"]
                    row.update(predicted_label=prediction, wrong_person=int(owners[tid] != g["person_id"]),
                               correct=int(prediction == g["label"]), status="matched_action")
            audit.append(row)
        for track in tr:
            tid = track["track_id"]
            if tid not in used_tracks and (frame, tid) in predictions:
                unmatched_predictions.append({"scene": scene, "frame": frame, "track_id": tid,
                                              "predicted_label": predictions[(frame, tid)]["label"]})
    return audit, unmatched_predictions


def summarize(audit, unmatched):
    emitted = [r for r in audit if r["status"] == "matched_action"]
    metrics = classification_metrics([r["gt_label"] for r in emitted], [r["predicted_label"] for r in emitted])
    eligible, matched = len(audit), len(emitted)
    wrong = sum(r["wrong_person"] for r in emitted)
    consistent_correct = sum(r["correct"] and not r["wrong_person"] for r in emitted)
    cm = np.zeros((3, 4), dtype=int)
    for r in audit:
        cm[r["gt_label"], r["predicted_label"] if r["status"] == "matched_action" else 3] += 1
    unmatched_counts = Counter(r["predicted_label"] for r in unmatched)
    # Count every eligible GT person-frame and unmatched emitted prediction.
    # This supplements conditional classification F1 with misses/false positives.
    tp = np.diag(cm[:, :3]).astype(float)
    pred_counts = cm[:, :3].sum(axis=0) + np.array([unmatched_counts[i] for i in range(3)])
    true_counts = cm.sum(axis=1)
    precision = np.divide(tp, pred_counts, out=np.zeros(3), where=pred_counts > 0)
    recall = np.divide(tp, true_counts, out=np.zeros(3), where=true_counts > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(3), where=precision + recall > 0)
    return {
        "eligible_person_frames": eligible, "matched_action_person_frames": matched,
        "action_coverage": matched / eligible if eligible else None,
        "wrong_person_count": wrong, "wrong_person_attribution_rate": wrong / matched if matched else None,
        "identity_consistent_correct_person_frames": consistent_correct,
        "identity_consistent_correct_rate_all_eligible": consistent_correct / eligible if eligible else None,
        "unmatched_action_predictions": len(unmatched), "matched_prediction_classification": metrics,
        "coverage_aware_macro_f1": float(f1.mean()),
        "coverage_aware_per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                                                      "f1": float(f1[i]), "support": int(true_counts[i])}
                                     for i, name in enumerate(CLASSES)},
        "confusion_with_abstentions": cm.tolist(), "person_frame_status_counts": dict(Counter(r["status"] for r in audit)),
    }


def main():
    protocol, entries = load_frozen_test()
    if protocol["action_window_frames"] != 32 or protocol["action_inference_stride"] != 1:
        raise RuntimeError("Unexpected frozen action inference settings")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(Path(protocol["checkpoint"]), map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != protocol["best_epoch"]:
        raise RuntimeError("Unexpected frozen model epoch")
    model = GCN_TCN(num_classes=3).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    prediction_rows, audit_rows, unmatched_rows, per_scene = [], [], [], []
    for entry in entries:
        scene = entry["scene"]
        tracks, predictions, abstentions = infer_scene(scene, entry["frames"], model, protocol, device)
        for (frame, tid), pred in sorted(predictions.items()):
            prediction_rows.append({"scene": scene, "frame": frame, "track_id": tid, "predicted_label": pred["label"],
                                    **{f"p_{name.lower()}": p for name, p in zip(CLASSES, pred["probabilities"])}})
        audit, unmatched = evaluate_scene(scene, entry["frames"], tracks, predictions, abstentions, protocol)
        audit_rows.extend(audit); unmatched_rows.extend(unmatched)
        metrics = summarize(audit, unmatched)
        per_scene.append({"scene": scene, "case": entry["case"], **metrics})
        print(scene, f"coverage {metrics['matched_action_person_frames']}/{metrics['eligible_person_frames']}",
              f"wrong-owner {metrics['wrong_person_count']}")

    aggregate = summarize(audit_rows, unmatched_rows)
    report = {"status": "frozen_test_action_evaluated", "protocol_sha256": sha256(PROTOCOL),
              "checkpoint_sha256": protocol["checkpoint_sha256"], "device": str(device),
              "scope": "causal rolling 32-frame windows; stride 1; visible GT after warm-up; no GT identity filtering during inference",
              "note": "Matched-prediction metrics are conditional on action coverage, not the same window protocol as training validation. Coverage-aware metrics include missed and unmatched actions.",
              "attribution_rule": protocol["attribution_rule"],
              "response_delay": None, "response_delay_reason": "No annotated within-sequence activity transitions in this dataset.",
              "aggregate": aggregate, "per_scene": per_scene}
    EVALUATION.mkdir(parents=True, exist_ok=True)
    (EVALUATION / "action_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, data, fields in (
        ("action_predictions.csv", prediction_rows, ["scene", "frame", "track_id", "predicted_label", "p_walking", "p_standing", "p_sitting"]),
        ("person_frame_audit.csv", audit_rows, list(audit_rows[0])),
        ("unmatched_action_predictions.csv", unmatched_rows, ["scene", "frame", "track_id", "predicted_label"]),
    ):
        with (EVALUATION / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader(); writer.writerows(data)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(aggregate["confusion_with_abstentions"])
    fig, ax = plt.subplots(figsize=(8, 5))
    plot = ax.imshow(cm, cmap="Blues", vmin=0)
    for i in range(3):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "#172C40")
    ax.set(xticks=range(4), yticks=range(3), xticklabels=(*CLASSES, "No prediction"), yticklabels=CLASSES,
           xlabel="Predicted activity", ylabel="Ground truth", title="Baseline A held-out person-frame evaluation")
    fig.colorbar(plot, ax=ax, label="Person-frames")
    fig.tight_layout(); fig.savefig(EVALUATION / "test_activity_confusion.png", dpi=180); plt.close(fig)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
