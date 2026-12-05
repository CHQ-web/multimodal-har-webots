"""Build labelled causal skeleton windows from Baseline A train/validation outputs.

Simulator identities and labels are used only for supervision and auditing.
The feature tensors contain predicted track boxes and RTMO keypoints, never
ground-truth coordinates or identities. The held-out test split is excluded.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/simulation"
RESULTS = ROOT / "results"
CLASSES = ("Walking", "Standing", "Sitting")
WINDOW, STRIDE = 32, 16
MIN_VALID_JOINTS, MIN_POSE_FRAMES = 6, 24
MIN_LABEL_FRAMES = 24
GT_IOU_THRESHOLD = 0.5


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for data in iter(lambda: file.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def box(row):
    values = np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values[2:] <= values[:2]):
        raise ValueError(f"Invalid boundary box: {row}")
    return values


def iou(a, b):
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(inter / max((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - inter, 1e-8))


def verify_stage(path, stage, filenames):
    receipt = json.loads((path / stage / "batch_receipt.json").read_text(encoding="utf-8"))
    for name in filenames:
        f = path / stage / name
        if sha256(f) != receipt["outputs"][name]:
            raise RuntimeError(f"Baseline output changed since validation: {f}")


def associate_labels(tracks_by_frame, gt_by_frame):
    """One-to-one IoU assignment for training labels, not tracker decisions."""
    labels = {}
    for frame, tracks in tracks_by_frame.items():
        gt = gt_by_frame.get(frame, [])
        cost = np.full((len(tracks), len(gt)), 1e6)
        for i, (track_id, track_box) in enumerate(tracks):
            for j, (gt_id, label, gt_box) in enumerate(gt):
                score = iou(track_box, gt_box)
                if score >= GT_IOU_THRESHOLD:
                    cost[i, j] = 1.0 - score
        if not cost.size:
            continue
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if cost[i, j] < 1e6:
                track_id = tracks[i][0]
                gt_id, label, _ = gt[j]
                labels[(track_id, frame)] = (gt_id, label, float(1 - cost[i, j]))
    return labels


def process_scene(entry):
    scene = entry["scene"]
    source, results = DATA / scene, RESULTS / scene
    meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    width, height, fps = int(meta["width"]), int(meta["height"]), float(meta["fps"])
    if (width, height, fps) != (1280, 720, 25.0):
        raise RuntimeError(f"Unexpected coordinate/time configuration: {scene}")
    for filename in ("ground_truth.csv", "metadata.json"):
        if sha256(source / filename) != entry["summary"]["sha256"][filename]:
            raise RuntimeError(f"Ground-truth or calibration file has changed: {scene}/{filename}")
    verify_stage(results, "tracking", ("trajectories.csv",))
    verify_stage(results, "pose", ("pose_raw.jsonl",))
    verify_stage(results, "association", ("keypoints.csv", "associations.csv"))

    pose_receipt = json.loads((results / "pose/batch_receipt.json").read_text(encoding="utf-8"))
    if "raw_rgb_sequence_sha256" not in pose_receipt["inputs"]:
        raise RuntimeError(f"Use the corrected raw RGB pose outputs, not the prior MP4 run: {scene}")

    gt_by_frame = defaultdict(list)
    timestamps = {}
    for row in read_csv(source / "ground_truth.csv"):
        frame = int(row["frame"])
        timestamp = float(row["timestamp"])
        if frame in timestamps and timestamps[frame] != timestamp:
            raise RuntimeError(f"Inconsistent time at {scene}, frame {frame}")
        timestamps[frame] = timestamp
        label = int(row["label"])
        if not 0 <= label < len(CLASSES) or row["activity"] != CLASSES[label]:
            raise RuntimeError(f"Inconsistent class label: {scene}, {row}")
        if row["visible"] == "1":
            gt_by_frame[frame].append((row["person_id"], label, box(row)))

    tracks_by_frame, track_boxes = defaultdict(list), defaultdict(dict)
    for row in read_csv(results / "tracking/trajectories.csv"):
        frame, tid = int(row["frame"]), int(row["track_id"])
        if frame in track_boxes[tid] or frame not in timestamps:
            raise RuntimeError(f"Duplicate or invalid track frame: {scene}, {tid}, {frame}")
        b = box(row)
        track_boxes[tid][frame] = b
        tracks_by_frame[frame].append((tid, b))

    # All skeleton features below originate from the estimated track box and
    # RTMO prediction. Invalid joints stay zero; they are never imputed from GT.
    joints = {tid: {frame: np.zeros((17, 4), dtype=np.float32) for frame in frames}
              for tid, frames in track_boxes.items()}
    joint_rows = set()
    for row in read_csv(results / "association/keypoints.csv"):
        tid, frame, jid = int(row["track_id"]), int(row["frame"]), int(row["joint_id"])
        key = (tid, frame, jid)
        if key in joint_rows or not 0 <= jid < 17 or frame not in track_boxes.get(tid, {}):
            raise RuntimeError(f"Invalid joint key: {scene}, {key}")
        joint_rows.add(key)
        if row["valid"] != "1":
            continue
        b = track_boxes[tid][frame]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        scale = max(b[3] - b[1], 1.0)
        x, y, confidence = float(row["x"]), float(row["y"]), float(row["confidence"])
        if not np.isfinite([x, y, confidence]).all():
            raise RuntimeError(f"Non-finite valid keypoint: {scene}, {key}")
        joints[tid][frame][jid] = [(x - cx) / scale, (y - cy) / scale, confidence, 1.0]
    expected = {(tid, frame, jid) for tid, frames in track_boxes.items() for frame in frames for jid in range(17)}
    if joint_rows != expected:
        raise RuntimeError(f"Missing joint slots: {scene}")

    labels = associate_labels(tracks_by_frame, gt_by_frame)
    samples, audit = [], []
    for tid, frames in sorted(track_boxes.items()):
        first, last = min(frames), max(frames)
        for start in range(first, last - WINDOW + 2, STRIDE):
            stop = start + WINDOW - 1
            indices = list(range(start, stop + 1))
            log = {"split": entry["split"], "scene_id": scene, "track_id": tid,
                   "start_frame": start, "end_frame": stop, "end_timestamp": timestamps[stop],
                   "valid_pose_frames": 0, "matched_label_frames": 0,
                   "gt_person_id": "", "label": "", "activity": "",
                   "mean_label_iou": "", "accepted": 0, "reason": ""}

            if not all(frame in frames for frame in indices):
                log["reason"] = "track_gap"
                audit.append(log)
                continue

            window = np.stack([joints[tid][frame] for frame in indices])
            valid_frames = int((window[:, :, 3].sum(axis=1) >= MIN_VALID_JOINTS).sum())
            log["valid_pose_frames"] = valid_frames
            matches = [labels[(tid, frame)] for frame in indices if (tid, frame) in labels]
            log["matched_label_frames"] = len(matches)

            if valid_frames < MIN_POSE_FRAMES:
                log["reason"] = "pose_coverage"
            elif len(matches) < MIN_LABEL_FRAMES or (tid, stop) not in labels:
                log["reason"] = "label_coverage"
            elif len({(gt_id, label) for gt_id, label, _ in matches}) != 1:
                log["reason"] = "identity_or_label_change"
            else:
                gt_id, label, _ = matches[0]
                b = np.array([frames[f] for f in indices], dtype=np.float32)
                cx = (b[:, 0] + b[:, 2]) / 2
                cy = (b[:, 1] + b[:, 3]) / 2
                motion = np.stack([
                    np.diff(cx, prepend=cx[0]) / width,
                    np.diff(cy, prepend=cy[0]) / height,
                    (b[:, 2] - b[:, 0]) / width,
                    (b[:, 3] - b[:, 1]) / height,
                ], axis=1).astype(np.float32)
                log.update(gt_person_id=gt_id, label=label, activity=CLASSES[label],
                           mean_label_iou=float(np.mean([m[2] for m in matches])), accepted=1, reason="accepted")
                samples.append((window.astype(np.float32), motion, label, log.copy()))
            audit.append(log)

    source_sha = {str(path.relative_to(ROOT)): sha256(path) for path in (
        source / "ground_truth.csv", source / "metadata.json", results / "tracking/trajectories.csv",
        results / "association/keypoints.csv", results / "pose/pose_raw.jsonl",
    )}
    return samples, audit, source_sha


def save_split(out, split, samples):
    if not samples:
        raise RuntimeError(f"No valid samples for {split}")
    x = np.stack([s[0] for s in samples]).astype(np.float32)
    motion = np.stack([s[1] for s in samples]).astype(np.float32)
    y = np.array([s[2] for s in samples], dtype=np.int64)
    records = [s[3] for s in samples]
    if x.shape != (len(samples), WINDOW, 17, 4) or motion.shape != (len(samples), WINDOW, 4):
        raise RuntimeError("Unexpected training tensor dimensions")
    if not np.isfinite(x).all() or not np.isfinite(motion).all():
        raise RuntimeError("Non-finite input feature")
    if set(y.tolist()) != {0, 1, 2}:
        raise RuntimeError(f"Missing a behaviour class in {split}")
    path = out / f"{split}_dataset.npz"
    np.savez_compressed(path, X=x, motion=motion, y=y,
                        scene_ids=np.array([r["scene_id"] for r in records]),
                        track_ids=np.array([r["track_id"] for r in records], dtype=np.int64),
                        start_frames=np.array([r["start_frame"] for r in records], dtype=np.int64),
                        end_frames=np.array([r["end_frame"] for r in records], dtype=np.int64),
                        gt_person_ids=np.array([r["gt_person_id"] for r in records]),
                        valid_pose_frames=np.array([r["valid_pose_frames"] for r in records], dtype=np.int64),
                        matched_label_frames=np.array([r["matched_label_frames"] for r in records], dtype=np.int64))
    return {"samples": len(samples), "class_counts": {name: int((y == i).sum()) for i, name in enumerate(CLASSES)},
            "X_shape": list(x.shape), "motion_shape": list(motion.shape), "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "training_dataset")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if not out.is_relative_to(RESULTS.resolve()) or out == RESULTS.resolve():
        parser.error("Choose a dedicated output directory inside experiments/results.")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite previous dataset: {out}. Choose --output-dir results/training_dataset_v2")

    manifest = json.loads((DATA / "dataset_manifest.json").read_text(encoding="utf-8"))
    entries = [e for e in manifest["sequences"] if e["split"] in ("train", "validation")]
    if not entries or any(e["state"] != "structural_QA_pass" for e in entries):
        raise RuntimeError("Expected validated train and validation captures")

    all_samples = defaultdict(list)
    all_audit, sources = [], {}
    for entry in sorted(entries, key=lambda e: (e["split"], e["scene"])):
        samples, audit, source_sha = process_scene(entry)
        all_samples[entry["split"]].extend(samples)
        all_audit.extend(audit)
        sources[entry["scene"]] = source_sha
        print(f'{entry["scene"]}: {len(samples)}/{len(audit)} accepted windows', flush=True)
    scenes = {split: {sample[3]["scene_id"] for sample in all_samples[split]} for split in ("train", "validation")}
    if scenes["train"] & scenes["validation"]:
        raise RuntimeError("Cross-split scene leakage")

    out.mkdir(parents=True, exist_ok=True)
    summary = {"class_labels": dict(enumerate(CLASSES)), "parameters": {
        "window_frames": WINDOW, "stride_frames": STRIDE, "fps": 25, "minimum_valid_joints": MIN_VALID_JOINTS,
        "minimum_pose_frames": MIN_POSE_FRAMES, "minimum_label_frames": MIN_LABEL_FRAMES,
        "label_iou_threshold": GT_IOU_THRESHOLD, "require_current_frame_label": True,
        "reject_mixed_identities_or_labels": True,
    }, "splits": {}, "sources": sources, "test_untouched": True,
        "note": "Validation windows are quality-filtered classifier inputs, not end-to-end attribution evaluation."}
    for split in ("train", "validation"):
        summary["splits"][split] = save_split(out, split, all_samples[split])
        summary["splits"][split]["audit_counts"] = dict(Counter(r["reason"] for r in all_audit if r["split"] == split))

    fields = list(all_audit[0])
    with (out / "window_audit.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_audit)
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["splits"], indent=2), flush=True)
    print(f"Dataset created: {out}")


if __name__ == "__main__":
    main()
