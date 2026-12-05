import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent

TRACK_FILE = ROOT / "results/tracking/trajectories.csv"
POSE_FILE = ROOT / "results/pose/pose_raw.jsonl"

OUTPUT_DIR = ROOT / "results/association"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IOU_THRESHOLD = 0.15
KEYPOINT_THRESHOLD = 0.3


def compute_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])

    return intersection / max(
        area_a + area_b - intersection, 1e-6
    )


# 读取 ByteTrack 结果
tracks = defaultdict(list)

with open(TRACK_FILE, newline="") as f:
    for row in csv.DictReader(f):
        tracks[int(row["frame"])].append({
            "id": int(row["track_id"]),
            "box": [
                float(row[k])
                for k in ["x1", "y1", "x2", "y2"]
            ]
        })


matched_count = 0
total_count = 0

with open(POSE_FILE) as pose_file, open(
    OUTPUT_DIR / "keypoints.csv", "w", newline=""
) as output:

    writer = csv.writer(output)

    writer.writerow([
        "frame", "track_id", "joint_id",
        "x", "y", "confidence", "valid"
    ])

    for line in pose_file:

        data = json.loads(line)
        frame_id = data["frame"]

        people = tracks[frame_id]

        keypoints = np.array(
            data["keypoints"]
        ).reshape(-1, 17, 2)

        scores = np.array(
            data["scores"]
        ).reshape(-1, 17)

        total_count += len(people)

        # 构建骨架外接框
        pose_boxes = []

        for kp, score in zip(keypoints, scores):
            valid = (
                (score >= KEYPOINT_THRESHOLD)
                & np.isfinite(kp).all(axis=1)
            )
            points = kp[valid]

            if len(points) < 4:
                pose_boxes.append(None)
                continue

            low = points.min(axis=0)
            high = points.max(axis=0)

            padding = (high - low) * 0.1

            pose_boxes.append(
                np.concatenate([
                    low - padding,
                    high + padding
                ])
            )

        # 计算匹配代价矩阵
        cost = np.full(
            (len(people), len(pose_boxes)),
            1e6
        )

        for i, person in enumerate(people):
            for j, box in enumerate(pose_boxes):

                if box is None:
                    continue

                iou = compute_iou(person["box"], box)

                if iou >= IOU_THRESHOLD:
                    cost[i, j] = 1 - iou

        # 匈牙利算法进行一对一匹配
        matches = {}

        if cost.size > 0:
            rows, cols = linear_sum_assignment(cost)

            for i, j in zip(rows, cols):
                if cost[i, j] < 1e6:
                    matches[i] = j

        matched_count += len(matches)

        # 保存每个人物的17个关节
        for i, person in enumerate(people):

            for joint in range(17):

                if i in matches:
                    j = matches[i]
                    x, y = keypoints[j, joint]
                    confidence = scores[j, joint]

                    valid = int(
                        confidence >= KEYPOINT_THRESHOLD
                        and np.isfinite([x, y]).all()
                    )

                    writer.writerow([
                        frame_id, person["id"], joint,
                        x if valid else "",
                        y if valid else "",
                        confidence, valid
                    ])

                else:
                    writer.writerow([
                        frame_id, person["id"], joint,
                        "", "", 0, 0
                    ])

print("Association completed")
print("Total track records:", total_count)
print("Matched records:", matched_count)
print("Matching coverage:",
      matched_count / max(total_count, 1))