from pathlib import Path
import argparse
import csv
import json

import cv2
from rtmlib import Body, draw_skeleton


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Estimate body pose from original Webots RGB PNG frames.")
    parser.add_argument("--scene", default="webots_walk_001")
    args = parser.parse_args()

    scene = ROOT / "data" / "simulation" / args.scene
    rgb_dir = scene / "rgb"
    out = ROOT / "results" / args.scene / "pose"
    out.mkdir(parents=True, exist_ok=True)

    # Webots timestamps are relative to the simulation, not the MP4's time zero.
    with (scene / "ground_truth.csv").open(newline="", encoding="utf-8") as file:
        timestamps = {}
        for row in csv.DictReader(file):
            frame_id, timestamp = int(row["frame"]), float(row["timestamp"])
            if frame_id in timestamps and timestamps[frame_id] != timestamp:
                raise RuntimeError(f"Inconsistent simulation timestamp: frame {frame_id}")
            timestamps[frame_id] = timestamp

    meta = json.loads((scene / "metadata.json").read_text(encoding="utf-8"))
    fps = float(meta["fps"])
    width, height = int(meta["width"]), int(meta["height"])
    expected_frames = int(meta.get("frames", len(timestamps)))
    frame_ids = list(range(1, expected_frames + 1))
    if sorted(timestamps) != frame_ids:
        raise RuntimeError("Simulation timestamps are missing or not consecutive.")
    paths = [rgb_dir / f"{frame_id:04d}.png" for frame_id in frame_ids]
    if len(list(rgb_dir.glob("*.png"))) != expected_frames or any(not path.is_file() for path in paths):
        raise RuntimeError(f"Original RGB sequence is incomplete: {rgb_dir}")

    body = Body(
        pose="rtmo",
        mode="lightweight",
        to_openpose=False,
        backend="onnxruntime",
        device="cpu",
    )
    # Keep the originally selected RTMO detection and keypoint thresholds.
    # PNG avoids the lossy MP4 colour/compression change that affected standing poses.
    body.pose_model.score_thr = 0.7
    writer = cv2.VideoWriter(
        str(out / "pose_video.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("Cannot create pose video.")

    frame_id = 0
    frames_with_pose = 0

    try:
        with (out / "pose_raw.jsonl").open("w", encoding="utf-8") as file:
            for frame_id, path in zip(frame_ids, paths):
                frame = cv2.imread(str(path))
                if frame is None or frame.shape[:2] != (height, width):
                    raise RuntimeError(f"Cannot read original RGB frame: {path}")
                keypoints, scores = body(frame)
                valid = (scores >= 0.3).sum(axis=1) >= 4
                keypoints = keypoints[valid]
                scores = scores[valid]
                frames_with_pose += int(len(keypoints) > 0)

                record = {
                    "frame": frame_id,
                    "timestamp": timestamps[frame_id],
                    "video_timestamp": (frame_id - 1) / fps,
                    "image_source": "webots_raw_png",
                    "keypoints": keypoints.tolist(),
                    "scores": scores.tolist(),
                }
                file.write(json.dumps(record) + "\n")

                result = frame.copy()
                if len(keypoints) > 0:
                    result = draw_skeleton(
                        result, keypoints, scores, openpose_skeleton=False, kpt_thr=0.3,
                    )
                writer.write(result)
                print(f"Frame {frame_id}: people={len(keypoints)}")
    finally:
        writer.release()

    print(f"Pose estimation completed: {frame_id} frames, {frames_with_pose} with pose")
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
