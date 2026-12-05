from pathlib import Path
import json
import cv2
from rtmlib import Body, draw_skeleton

ROOT = Path(__file__).resolve().parent
VIDEO_PATH = ROOT / "data" / "test.mp4"
OUTPUT_DIR = ROOT / "results" / "pose"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 加载 RTMO-s
body = Body(
    pose="rtmo",
    mode="lightweight",
    to_openpose=False,
    backend="onnxruntime",
    device="cpu"
)

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

fps = cap.get(cv2.CAP_PROP_FPS)
width, height = 1280, 720

writer = cv2.VideoWriter(
    str(OUTPUT_DIR / "pose_video.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

frame_id = 0

with open(
    OUTPUT_DIR / "pose_raw.jsonl",
    "w",
    encoding="utf-8"
) as file:

    while True:
        success, frame = cap.read()

        if not success:
            break

        frame_id += 1

        frame = cv2.resize(frame, (width, height))

        # RTMO 人体姿态估计
        keypoints, scores = body(frame)

        # 排除无有效检测的占位结果
        valid = (scores >= 0.3).sum(axis=1) >= 4
        keypoints = keypoints[valid]
        scores = scores[valid]

        # 保存每帧骨架数据
        record = {
            "frame": frame_id,
            "timestamp": (frame_id - 1) / fps,
            "keypoints": keypoints.tolist(),
            "scores": scores.tolist()
        }

        file.write(json.dumps(record) + "\n")

        # 绘制骨架
        result = frame.copy()

        if len(keypoints) > 0:
            result = draw_skeleton(
                result,
                keypoints,
                scores,
                openpose_skeleton=False,
                kpt_thr=0.3
            )

        writer.write(result)

        print(
            f"Frame: {frame_id}, "
            f"People: {len(keypoints)}"
        )

cap.release()
writer.release()

print("RTMO pose estimation completed.")