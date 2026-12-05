"""Proposal-aligned detection footpoint to planar LiDAR cluster association.

This is a geometry-only pilot. It does not change ByteTrack, use actor ground
truth, or calculate the proposed track-to-cluster association cost yet.
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parent


def floor_intersection(box, meta, floor_z=0.0):
    """Intersect the box bottom-centre camera ray with z=floor_z."""
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return None
    u, v = (x1 + x2) / 2, y2
    width, height = meta["width"], meta["height"]
    # A clipped bottom boundary is not a reliable observation of the feet.
    if not (0 <= u < width and 0 <= v < height - 1):
        return None
    focal = width / (2 * np.tan(meta["camera_fov"] / 2))
    cx, cy = (width - 1) / 2, (height - 1) / 2
    camera_ray = np.array([1.0, -(u - cx) / focal, -(v - cy) / focal])
    rc = np.asarray(meta["camera_rotation_matrix"]).reshape(3, 3)
    tc = np.asarray(meta["camera_position"])
    direction = rc @ camera_ray
    if direction[2] >= -1e-8:
        return None
    distance = (floor_z - tc[2]) / direction[2]
    if distance <= 0:
        return None
    return (tc + distance * direction)[:2]


def scan_clusters(beams, number_of_beams, gap, min_points, max_span):
    """Segment adjacent 2D scan returns; reject tiny and oversized segments.

    Missing beams and large Cartesian gaps create cluster boundaries. For a
    full-circle scan, the first and last segments can be connected.
    """
    groups = []
    current = []
    last_beam = None
    previous = None
    for beam, point in sorted(beams.items()):
        if previous is not None and (
            beam != last_beam + 1 or np.linalg.norm(point - previous) > gap
        ):
            groups.append(current)
            current = []
        current.append(point)
        previous, last_beam = point, beam
    if current:
        groups.append(current)

    if len(groups) > 1 and 0 in beams and number_of_beams - 1 in beams:
        if np.linalg.norm(beams[0] - beams[number_of_beams - 1]) <= gap:
            groups[0] = groups[-1] + groups[0]
            groups.pop()

    clusters = []
    for group in groups:
        points = np.asarray(group)
        span = float(np.linalg.norm(np.ptp(points, axis=0)))
        if len(points) < min_points or span > max_span:
            continue
        clusters.append({
            "id": len(clusters),
            "point_count": len(points),
            "span_m": span,
            "center": np.median(points, axis=0),
        })
    return clusters


def associate(footpoints, clusters, gate):
    """One-to-one gated assignment using detection-to-cluster distance in m."""
    cost = np.full((len(footpoints), len(clusters)), 1e6)
    for i, footpoint in enumerate(footpoints):
        if footpoint is None:
            continue
        for j, cluster in enumerate(clusters):
            distance = np.linalg.norm(footpoint - cluster["center"])
            if distance <= gate:
                cost[i, j] = distance
    matches = {}
    if cost.size:
        rows, cols = linear_sum_assignment(cost)
        matches = {i: (j, float(cost[i, j])) for i, j in zip(rows, cols) if cost[i, j] < 1e6}
    return matches


def draw_topdown(beams, footpoints, clusters, matches, meta, frame, gate):
    """Visualize only detector and LiDAR estimates, not actor annotations."""
    image = np.full((720, 800, 3), 248, dtype=np.uint8)
    xmin, xmax, ymin, ymax = -6.0, 6.0, -7.0, 7.0
    scale = min(660 / (xmax - xmin), 580 / (ymax - ymin))

    def xy(point):
        return (int(round(400 + (point[0] - (xmin + xmax) / 2) * scale)),
                int(round(360 - (point[1] - (ymin + ymax) / 2) * scale)))

    for x in range(-5, 6):
        cv2.line(image, xy((x, ymin)), xy((x, ymax)), (228, 228, 228), 1)
    for y in range(-6, 7):
        cv2.line(image, xy((xmin, y)), xy((xmax, y)), (228, 228, 228), 1)
    for point in beams.values():
        cv2.circle(image, xy(point), 2, (160, 160, 160), -1)
    for cluster in clusters:
        cv2.circle(image, xy(cluster["center"]), 5, (160, 80, 160), 2)
    for i, footpoint in enumerate(footpoints):
        if footpoint is None:
            continue
        p = xy(footpoint)
        cv2.circle(image, p, int(gate * scale), (180, 220, 245), 1)
        cv2.circle(image, p, 5, (0, 150, 255), -1)
        if i in matches:
            j, distance = matches[i]
            q = xy(clusters[j]["center"])
            cv2.line(image, p, q, (60, 165, 60), 2)
            cv2.circle(image, q, 5, (55, 145, 55), -1)
            cv2.putText(image, f"{distance:.2f} m", (q[0] + 10, q[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (45, 100, 45), 1, cv2.LINE_AA)

    for label, point, color in (
        ("Camera", meta["camera_position"], (210, 110, 30)),
        ("LiDAR", meta["lidar_position"], (70, 70, 190)),
    ):
        p = xy(point)
        cv2.circle(image, p, 6, color, -1)
        cv2.putText(image, label, (p[0] + 9, p[1] + 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.44, color, 1, cv2.LINE_AA)

    cv2.putText(image, f"Ground-plane association | Frame {frame:04d}", (26, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(image, "Gray: scan returns   Orange: box footpoint   Green: eligible matched cluster",
                (26, 686), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (60, 60, 60), 1, cv2.LINE_AA)
    return image


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(file.read()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="webots_walk_001")
    parser.add_argument("--cluster-gap", type=float, default=0.35)
    parser.add_argument("--min-points", type=int, default=2)
    parser.add_argument("--max-span", type=float, default=1.2)
    parser.add_argument("--gate", type=float, default=0.8)
    parser.add_argument("--floor-z", type=float, default=0.0)
    args = parser.parse_args()
    if min(args.cluster_gap, args.min_points, args.max_span, args.gate) <= 0:
        parser.error("Geometry thresholds must be positive.")

    scene = ROOT / "data/simulation" / args.scene
    results = ROOT / "results" / args.scene
    out = results / "lidar_geometry"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = scene / "metadata.json"
    lidar_path = scene / "lidar.csv"
    detection_path = results / "tracking/detections.csv"
    with meta_path.open(encoding="utf-8") as file:
        meta = json.load(file)

    rl = np.asarray(meta["lidar_rotation_matrix"]).reshape(3, 3)
    tl = np.asarray(meta["lidar_position"])
    scans = defaultdict(dict)
    timestamps = {}
    beam_counts = defaultdict(set)
    with lidar_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            frame, beam = int(row["frame"]), int(row["beam"])
            timestamp = float(row["timestamp"])
            if frame in timestamps and not np.isclose(timestamps[frame], timestamp):
                raise RuntimeError(f"Inconsistent scan timestamps at frame {frame}.")
            timestamps[frame] = timestamp
            if beam in beam_counts[frame]:
                raise RuntimeError(f"Duplicate beam {beam} at frame {frame}.")
            beam_counts[frame].add(beam)
            if row["valid"] != "1":
                continue
            local = np.array([float(row[k]) for k in ("x", "y", "z")])
            if np.isfinite(local).all():
                scans[frame][beam] = (rl @ local + tl)[:2]

    number_of_beams = int(meta["lidar_resolution"])
    expected_beams = set(range(number_of_beams))
    if any(beams != expected_beams for beams in beam_counts.values()):
        raise RuntimeError("Incomplete scan beam records; represent missing returns as valid=0.")

    detections = defaultdict(list)
    with detection_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            detections[int(row["frame"])].append(row)
    if set(detections) - set(timestamps):
        raise RuntimeError("Detection frames are missing corresponding LiDAR scans.")

    writer = cv2.VideoWriter(str(out / "ground_plane_match.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             float(meta["fps"]), (800, 720))
    if not writer.isOpened():
        raise RuntimeError("Cannot create ground-plane visualization.")

    matched_distances = []
    total = 0
    try:
        with (out / "clusters.csv").open("w", newline="", encoding="utf-8") as cluster_file, (
            out / "geometry_matches.csv"
        ).open("w", newline="", encoding="utf-8") as match_file:
            cw, mw = csv.writer(cluster_file), csv.writer(match_file)
            cw.writerow(["frame", "timestamp", "cluster_id", "world_x", "world_y", "point_count", "span_m"])
            mw.writerow([
                "frame", "timestamp", "detection_id", "confidence", "foot_x", "foot_y", "cluster_id",
                "cluster_x", "cluster_y", "cluster_points", "distance_m", "eligible",
            ])
            for frame in sorted(timestamps):
                clusters = scan_clusters(scans[frame], number_of_beams, args.cluster_gap,
                                         args.min_points, args.max_span)
                for c in clusters:
                    cw.writerow([frame, timestamps[frame], c["id"], *c["center"], c["point_count"], c["span_m"]])
                footpoints = [floor_intersection([float(d[k]) for k in ("x1", "y1", "x2", "y2")], meta,
                                                 args.floor_z) for d in detections[frame]]
                matches = associate(footpoints, clusters, args.gate)
                total += len(footpoints)
                for i, (det, footpoint) in enumerate(zip(detections[frame], footpoints)):
                    xy = list(footpoint) if footpoint is not None else ["", ""]
                    if i in matches:
                        j, distance = matches[i]
                        c = clusters[j]
                        matched_distances.append(distance)
                        evidence = [c["id"], *c["center"], c["point_count"], distance, 1]
                    else:
                        evidence = ["", "", "", "", "", 0]
                    mw.writerow([frame, timestamps[frame], i, det["confidence"], *xy, *evidence])
                topdown = draw_topdown(scans[frame], footpoints, clusters, matches, meta, frame, args.gate)
                writer.write(topdown)
                if frame == 32:
                    cv2.imwrite(str(out / "ground_plane_frame_0032.png"), topdown)
    finally:
        writer.release()

    report = {
        "status": "pilot_geometry_only_not_tracker_ablation",
        "scene": args.scene,
        "parameters": vars(args),
        "input_sha256": {path.name: sha256(path) for path in (meta_path, lidar_path, detection_path)},
        "frames": len(timestamps),
        "detections": total,
        "eligible_matches": len(matched_distances),
        "provisional_gate_coverage": len(matched_distances) / max(total, 1),
        "median_detection_to_cluster_distance_m": float(np.median(matched_distances)) if matched_distances else None,
        "max_detection_to_cluster_distance_m": max(matched_distances, default=None),
    }
    (out / "geometry_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
