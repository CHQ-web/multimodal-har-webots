import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parent
IOU_THRESHOLD = 0.15
KEYPOINT_THRESHOLD = 0.3


def compute_iou(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    intersection = np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])))
    area_a = np.prod(np.maximum(0, a[2:] - a[:2]))
    area_b = np.prod(np.maximum(0, b[2:] - b[:2]))
    return float(intersection / max(area_a + area_b - intersection, 1e-6))


def skeleton_box(keypoints, scores):
    valid = (scores >= KEYPOINT_THRESHOLD) & np.isfinite(keypoints).all(axis=1)
    points = keypoints[valid]
    if len(points) < 4:
        return None
    low, high = points.min(axis=0), points.max(axis=0)
    padding = 0.1 * (high - low)
    return np.concatenate([low - padding, high + padding])


def main():
    parser = argparse.ArgumentParser(description="Associate Webots skeletons with ByteTrack IDs.")
    parser.add_argument("--scene", default="webots_walk_001")
    args = parser.parse_args()

    result = ROOT / "results" / args.scene
    out = result / "association"
    out.mkdir(parents=True, exist_ok=True)

    tracks = defaultdict(list)
    with (result / "tracking/trajectories.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            tracks[int(row["frame"])].append({
                "id": int(row["track_id"]),
                "box": [float(row[k]) for k in ("x1", "y1", "x2", "y2")],
            })

    with (result / "pose/pose_raw.jsonl").open(encoding="utf-8") as file:
        poses = {record["frame"]: record for record in map(json.loads, file)}

    missing = set(tracks) - set(poses)
    if missing:
        raise RuntimeError(f"Missing RTMO frame records: {sorted(missing)}")

    total_count = 0
    matched_count = 0
    with (out / "keypoints.csv").open("w", newline="", encoding="utf-8") as joints_file, (
        out / "associations.csv"
    ).open("w", newline="", encoding="utf-8") as pairs_file:
        joints = csv.writer(joints_file)
        pairs = csv.writer(pairs_file)
        joints.writerow(["frame", "track_id", "joint_id", "x", "y", "confidence", "valid"])
        pairs.writerow(["frame", "timestamp", "track_id", "pose_index", "iou", "matched"])

        for frame_id in sorted(tracks):
            people = tracks[frame_id]
            data = poses[frame_id]
            keypoints = np.asarray(data["keypoints"], dtype=float).reshape(-1, 17, 2)
            scores = np.asarray(data["scores"], dtype=float).reshape(-1, 17)
            pose_boxes = [skeleton_box(kp, score) for kp, score in zip(keypoints, scores)]
            total_count += len(people)

            # Large cost for infeasible pairs prevents forced low-IoU matches.
            cost = np.full((len(people), len(pose_boxes)), 1e6)
            for i, person in enumerate(people):
                for j, box in enumerate(pose_boxes):
                    if box is not None:
                        iou = compute_iou(person["box"], box)
                        if iou >= IOU_THRESHOLD:
                            cost[i, j] = 1 - iou

            matches = {}
            if cost.size:
                rows, cols = linear_sum_assignment(cost)
                matches = {i: j for i, j in zip(rows, cols) if cost[i, j] < 1e6}
            matched_count += len(matches)

            for i, person in enumerate(people):
                j = matches.get(i)
                pairs.writerow([
                    frame_id, data["timestamp"], person["id"],
                    j if j is not None else "",
                    1 - cost[i, j] if j is not None else "",
                    int(j is not None),
                ])

                for joint in range(17):
                    if j is None:
                        joints.writerow([frame_id, person["id"], joint, "", "", 0, 0])
                        continue
                    x, y = keypoints[j, joint]
                    confidence = scores[j, joint]
                    valid = int(np.isfinite([x, y, confidence]).all() and confidence >= KEYPOINT_THRESHOLD)
                    joints.writerow([
                        frame_id, person["id"], joint,
                        x if valid else "", y if valid else "",
                        confidence if np.isfinite(confidence) else 0, valid,
                    ])

    print("Pose association completed.")
    print(f"Total track records: {total_count}")
    print(f"Matched records: {matched_count}")
    print(f"Matching coverage: {matched_count / max(total_count, 1):.2%}")
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
