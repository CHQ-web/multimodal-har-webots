"""Shared frozen-test checks and per-frame geometry for Baseline A metrics."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA = ROOT / "data/simulation"
PROTOCOL = RESULTS / "baseline_A_frozen_protocol.json"
EVALUATION = RESULTS / "baseline_A_test_evaluation"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_frozen_test():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["group"] != "A_standard_visual_ByteTrack" or not protocol["test_tuning_prohibited"]:
        raise RuntimeError("Invalid frozen Baseline A protocol")
    if sha256(Path(protocol["checkpoint"])) != protocol["checkpoint_sha256"]:
        raise RuntimeError("Frozen classifier checkpoint mismatch")
    if sha256(DATA / "dataset_manifest.json") != protocol["manifest_sha256"]:
        raise RuntimeError("Frozen manifest mismatch")
    for name, expected in protocol["source_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise RuntimeError(f"Frozen source mismatch: {name}")
    manifest = json.loads((DATA / "dataset_manifest.json").read_text(encoding="utf-8"))
    entries = [x for x in manifest["sequences"] if x["split"] == "test"]
    if set(e["scene"] for e in entries) != set(protocol["test_scenes"]):
        raise RuntimeError("Unexpected test scenes")
    for entry in entries:
        scene = entry["scene"]
        for name in ("ground_truth.csv", "metadata.json", "video.mp4"):
            if sha256(DATA / scene / name) != entry["summary"]["sha256"][name]:
                raise RuntimeError(f"Test source changed: {scene}/{name}")
        for stage in ("tracking", "pose", "association"):
            folder = RESULTS / scene / stage
            receipt = json.loads((folder / "batch_receipt.json").read_text(encoding="utf-8"))
            for name, expected in receipt["outputs"].items():
                if sha256(folder / name) != expected:
                    raise RuntimeError(f"Test output changed: {scene}/{stage}/{name}")
            if stage == "pose" and "raw_rgb_sequence_sha256" not in receipt["inputs"]:
                raise RuntimeError("Wrong pose input protocol")
            checkpoint = protocol["runtime"]["models"].get(stage)
            if checkpoint is not None and receipt["inputs"].get("checkpoint_sha256") != checkpoint["sha256"]:
                raise RuntimeError(f"Detector/pose weights changed: {scene}/{stage}")
    return protocol, sorted(entries, key=lambda e: e["scene"])


def box(row):
    result = np.array([float(row[k]) for k in ("x1", "y1", "x2", "y2")])
    if not np.isfinite(result).all() or np.any(result[2:] <= result[:2]):
        raise ValueError(f"Invalid bbox: {row}")
    return result


def iou_matrix(gt, tracker):
    a = np.asarray(gt, dtype=float).reshape(-1, 4)
    b = np.asarray(tracker, dtype=float).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) -
                              np.maximum(a[:, None, :2], b[None, :, :2])).prod(axis=2)
    union = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def read_tracks(scene, result_root=RESULTS):
    frames = defaultdict(list)
    for row in rows(result_root / scene / "tracking/trajectories.csv"):
        frames[int(row["frame"])].append({"track_id": int(row["track_id"]), "box": box(row)})
    return frames


def read_gt(scene):
    frames = defaultdict(list)
    for row in rows(DATA / scene / "ground_truth.csv"):
        if row["visible"] == "1":
            frames[int(row["frame"])].append({"person_id": row["person_id"], "label": int(row["label"]), "box": box(row)})
    return frames


def geometric_matches(gt, tracks, threshold=0.5):
    similarity = iou_matrix([g["box"] for g in gt], [t["box"] for t in tracks])
    if similarity.size == 0:
        return []
    cost = np.where(similarity >= threshold, 1 - similarity, 1e6)
    row, col = linear_sum_assignment(cost)
    return [(int(i), int(j), float(similarity[i, j])) for i, j in zip(row, col) if cost[i, j] < 1e6]
