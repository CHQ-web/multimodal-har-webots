import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent


def project_points(points, meta):
    """Project Webots FLU LiDAR points through world coordinates into RGB pixels."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    rl = np.asarray(meta["lidar_rotation_matrix"]).reshape(3, 3)
    tl = np.asarray(meta["lidar_position"])
    rc = np.asarray(meta["camera_rotation_matrix"]).reshape(3, 3)
    tc = np.asarray(meta["camera_position"])
    width, height = int(meta["width"]), int(meta["height"])

    world = points @ rl.T + tl
    camera = (world - tc) @ rc
    valid = np.isfinite(camera).all(axis=1) & (camera[:, 0] > 0.05)
    world, camera = world[valid], camera[valid]

    # Webots camera axes: +X forward, +Y left, +Z up.
    depth = camera[:, 0]
    focal = width / (2 * np.tan(meta["camera_fov"] / 2))
    u = (width - 1) / 2 - focal * camera[:, 1] / depth
    v = (height - 1) / 2 - focal * camera[:, 2] / depth
    pixels = np.column_stack((u, v))

    in_image = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return pixels[in_image], depth[in_image], world[in_image]


def select_support(depth, inside, depth_band, min_support):
    """Nearest depth interval with enough in-box returns (single-person pilot)."""
    for distance in np.sort(depth[inside]):
        selected = inside & (depth >= distance) & (depth <= distance + depth_band)
        if selected.sum() >= min_support:
            return selected
    return np.zeros(len(depth), dtype=bool)


def main():
    parser = argparse.ArgumentParser(description="Match Webots 2D LiDAR observations to RF-DETR detections.")
    parser.add_argument("--scene", default="webots_walk_001")
    parser.add_argument("--depth-band", type=float, default=0.5)
    parser.add_argument("--min-support", type=int, default=3)
    args = parser.parse_args()
    if args.depth_band <= 0 or args.min_support <= 0:
        parser.error("depth-band and min-support must be positive")

    scene = ROOT / "data/simulation" / args.scene
    result = ROOT / "results" / args.scene
    out = result / "lidar_match"
    out.mkdir(parents=True, exist_ok=True)

    with (scene / "metadata.json").open(encoding="utf-8") as file:
        meta = json.load(file)
    width, height, fps = int(meta["width"]), int(meta["height"]), float(meta["fps"])

    scans = defaultdict(list)
    timestamps = {}
    with (scene / "lidar.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            frame_id = int(row["frame"])
            timestamps[frame_id] = float(row["timestamp"])
            if row["valid"] == "1":
                scans[frame_id].append([float(row[axis]) for axis in ("x", "y", "z")])

    detections = defaultdict(list)
    with (result / "tracking/detections.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            detections[int(row["frame"])].append(row)

    cap = cv2.VideoCapture(str(scene / "video.mp4"))
    if not cap.isOpened():
        raise RuntimeError("Cannot open simulation video.")
    if not np.isclose(cap.get(cv2.CAP_PROP_FPS), fps):
        cap.release()
        raise RuntimeError("Video frame rate differs from sensor metadata.")

    writer = cv2.VideoWriter(
        str(out / "lidar_match_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create LiDAR matching video.")

    frame_id = 0
    total_detections = 0
    matched = 0
    support_counts = []

    try:
        with (out / "lidar_matches.csv").open("w", newline="", encoding="utf-8") as file:
            csv_writer = csv.writer(file)
            csv_writer.writerow([
                "frame", "timestamp", "detection_id", "confidence",
                "candidate_points", "support_points", "world_x", "world_y", "depth", "matched",
            ])

            while True:
                success, frame = cap.read()
                if not success:
                    break
                frame_id += 1
                if frame_id not in timestamps:
                    raise RuntimeError(f"Missing LiDAR scan for frame {frame_id}.")
                if frame.shape[:2] != (height, width):
                    raise RuntimeError("Video resolution differs from camera metadata.")

                pixels, depth, world = project_points(scans[frame_id], meta)

                # Yellow: all projected points, including the background.
                for u, v in pixels:
                    cv2.circle(frame, (int(u), int(v)), 3, (0, 200, 255), -1)

                for detection_id, det in enumerate(detections[frame_id]):
                    box = [float(det[k]) for k in ("x1", "y1", "x2", "y2")]
                    x1, y1, x2, y2 = box
                    inside = (
                        (pixels[:, 0] >= x1) & (pixels[:, 0] <= x2)
                        & (pixels[:, 1] >= y1) & (pixels[:, 1] <= y2)
                    )
                    selected = select_support(depth, inside, args.depth_band, args.min_support)
                    count = int(selected.sum())
                    total_detections += 1

                    if count:
                        point = np.median(world[selected], axis=0)
                        position = [point[0], point[1], np.median(depth[selected])]
                        support_counts.append(count)
                        matched += 1
                    else:
                        position = ["", "", ""]

                    csv_writer.writerow([
                        frame_id, timestamps[frame_id], detection_id, det["confidence"],
                        int(inside.sum()), count, *position, int(count > 0),
                    ])

                    # Green: selected support points (not ground-truth human labels).
                    for u, v in pixels[selected]:
                        cv2.circle(frame, (int(u), int(v)), 5, (0, 255, 0), -1)

                    color = (0, 255, 0) if count else (0, 120, 255)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.putText(
                        frame, f"LiDAR support: {count}", (int(x1), max(20, int(y1) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                    )

                writer.write(frame)
                if frame_id == 32:
                    cv2.imwrite(str(out / "lidar_match_frame_0032.png"), frame)
                print(f"Frame {frame_id}: {len(detections[frame_id])} detections")
    finally:
        cap.release()
        writer.release()

    if frame_id != len(timestamps) or any(i > frame_id for i in detections):
        raise RuntimeError("Video, LiDAR and detection frame counts are inconsistent.")

    print(f"LiDAR matching completed: {frame_id} frames")
    print(f"Matched detections: {matched}/{total_detections}")
    if support_counts:
        print(f"Support point count range: {min(support_counts)}-{max(support_counts)}")
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
