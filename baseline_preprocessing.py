import csv
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parent

KEYPOINT_FILE = ROOT / "results/association/keypoints.csv"
TRACK_FILE = ROOT / "results/tracking/trajectories.csv"

OUTPUT_DIR = ROOT / "results/preprocessing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_SIZE = 32
STRIDE = 16
MIN_VALID_FRAMES = 24

boxes = {}
tracks = defaultdict(dict)

# 读取人物边界框
with open(TRACK_FILE, newline="") as f:
    for row in csv.DictReader(f):
        track_id = int(row["track_id"])
        frame = int(row["frame"])

        boxes[(track_id, frame)] = [
            float(row[k])
            for k in ["x1", "y1", "x2", "y2"]
        ]

# 读取骨架并执行归一化
with open(KEYPOINT_FILE, newline="") as f:
    for row in csv.DictReader(f):

        track_id = int(row["track_id"])
        frame = int(row["frame"])
        joint = int(row["joint_id"])

        if frame not in tracks[track_id]:
            tracks[track_id][frame] = np.zeros(
                (17, 4), dtype=np.float32
            )

        if int(row["valid"]) == 0:
            continue

        x1, y1, x2, y2 = boxes[(track_id, frame)]

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        height = max(y2 - y1, 1)

        x = (float(row["x"]) - center_x) / height
        y = (float(row["y"]) - center_y) / height

        tracks[track_id][frame][joint] = [
            x,
            y,
            float(row["confidence"]),
            1
        ]

# 构建连续时序窗口
samples = []
motion = []
track_ids = []
start_frames = []

for track_id, frames in tracks.items():

    first = min(frames)
    last = max(frames)

    for start in range(
        first, last - WINDOW_SIZE + 2, STRIDE
    ):

        indices = list(range(
            start, start + WINDOW_SIZE
        ))

        # 不跨越轨迹中断
        if not all(i in frames for i in indices):
            continue

        window = np.stack([
            frames[i] for i in indices
        ])

        # 至少有6个有效关节的帧
        valid_frames = (
            window[:, :, 3].sum(axis=1) >= 6
        ).sum()

        if valid_frames < MIN_VALID_FRAMES:
            continue

        # 保留人物整体移动信息
        b = np.array([
            boxes[(track_id, i)]
            for i in indices
        ], dtype=np.float32)

        cx = (b[:, 0] + b[:, 2]) / 2
        cy = (b[:, 1] + b[:, 3]) / 2

        features = np.stack([
            np.diff(cx, prepend=cx[0]) / 1280,
            np.diff(cy, prepend=cy[0]) / 720,
            (b[:, 2] - b[:, 0]) / 1280,
            (b[:, 3] - b[:, 1]) / 720
        ], axis=1)

        samples.append(window)
        motion.append(features)
        track_ids.append(track_id)
        start_frames.append(start)

X = np.asarray(samples, dtype=np.float32).reshape(
    -1, WINDOW_SIZE, 17, 4
)

M = np.asarray(motion, dtype=np.float32).reshape(
    -1, WINDOW_SIZE, 4
)

np.savez_compressed(
    OUTPUT_DIR / "skeleton_dataset.npz",
    X=X,
    motion=M,
    track_ids=np.array(track_ids),
    start_frames=np.array(start_frames)
)

print("Preprocessing completed")
print("Skeleton shape:", X.shape)
print("Motion shape:", M.shape)
print("Total samples:", len(X))