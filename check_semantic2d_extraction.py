"""Audit Semantic2D detections, cached predictions, identity joins and the RGB/scan clocks."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from extract_semantic2d import BATCH, PRODUCTS, index, observations, read
from real_data import BASE, checksum, write_json


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def box_of(row):
    box = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
    require(np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1], "Invalid box")
    return box


def check_pose(person, item, used):
    kp = np.asarray(person["keypoints"])
    score = np.asarray(person["scores"], dtype=np.float32)
    require(kp.shape == (17, 2) and score.shape == (17,), "Invalid COCO-17 dimensions")
    require(np.isfinite(kp).all() and np.isfinite(score).all(), "Nonfinite skeleton")
    mask = score >= .3
    require(mask.astype(int).tolist() == person["mask"] and mask.sum() == person["valid_joints"],
            "Mask or joint count mismatch")
    if person["source"] == "missing":
        require(not kp.any() and not score.any(), "Missing skeleton has nonzero data")
        return
    require(person["source"] == "full" and mask.sum() >= 4, "Invalid skeleton source")
    candidates = np.flatnonzero((item["scores"] == score).all(axis=1)
                                & (item["keypoints"] == kp).all(axis=(1, 2)))
    available = [k for k in candidates if k not in used]
    require(available, "Unmatched or reused RTMO skeleton")
    used.add(available[0])


def verify(root, dst, limit):
    _, meta, rows, fps = index(root)
    rows = rows[:limit or None]
    summary, cfg = read(dst/"summary.json"), read(dst/"config.json")
    n = len(rows)
    require(summary["done"] == summary["frames"] == cfg["frames"] == n, "Frame count mismatch")
    require(cfg["source"] == meta and cfg["batch"] == BATCH and summary["tracker_fps"] == fps,
            "Source or clock mismatch")
    require(summary["gpu"]["provider"] == "CUDAExecutionProvider", "Wrong inference provider")
    for name in PRODUCTS:
        require(checksum(dst/name) == summary["sha256"][name], "Modified " + name)
    with (root/"results/semantic2d_calibration_v1/pairs_scan_end.csv").open(encoding="utf8") as f:
        pairs = list(csv.DictReader(f))
    origin = int(rows[0]["rgb_ns"])
    stats, length = Counter(), Counter()
    sizes = defaultdict(Counter)
    scan_frames = 0
    usable = np.zeros(17, dtype=np.int64)
    with (dst/"detections.csv").open(encoding="utf8") as det, (
            dst/"trajectories.csv").open(encoding="utf8") as trk, (
            dst/"poses.jsonl").open(encoding="utf8") as poses:
        detections, tracks = csv.DictReader(det), csv.DictReader(trk)
        for start in range(0, n, BATCH):
            cache = dst/"observations"/f"{start:06d}.npz"
            require(cache.exists(), f"Missing cache at {start}")
            batch = rows[start:start+BATCH]
            for i, item in enumerate(observations(cache, None, batch, None), start):
                frame = json.loads(next(poses))
                require(frame["frame"] == i == int(pairs[i]["rgb_index"]), f"Frame mismatch {i}")
                for field in ("rgb_ns", "arrival_ns", "scan_index"):
                    require(frame[field] == int(rows[i][field]) == int(pairs[i][field]), f"{field} at {i}")
                require(frame["timestamp_s"] == (frame["rgb_ns"]-origin)/1e9, "Timestamp mismatch")
                scan_frames += frame["scan_index"] >= 0
                for b, c in zip(item["boxes"], item["confidence"], strict=True):
                    r = next(detections)
                    require(int(r["frame"]) == i and box_of(r) == b.tolist()
                            and float(r["confidence"]) == float(c) and 0 <= c <= 1, "Detection mismatch")
                stats["detections"] += len(item["boxes"])
                stats["low_confidence"] += int((item["confidence"] < .5).sum())
                stats["raw_poses"] += int(((item["scores"] >= .3).sum(axis=1) >= 4).sum())
                stats["frames_with_tracks"] += bool(frame["tracks"])
                stats["frames_with_6_joints"] += any(t["valid_joints"] >= 6 for t in frame["tracks"])
                seen, used = set(), set()
                for t in frame["tracks"]:
                    tid = t["track_id"]
                    require(tid >= 0 and tid not in seen, f"Duplicate ID at {i}")
                    seen.add(tid)
                    r = next(tracks)
                    require(int(r["frame"]) == i and int(r["track_id"]) == tid
                            and box_of(r) == t["box"], f"Trajectory mismatch at {i}")
                    check_pose(t, item, used)
                    length[tid] += 1
                    usable += t["mask"]
                    h = t["box"][3] - t["box"][1]
                    group = "under_64" if h < 64 else "64_to_under_128" if h < 128 else "128_plus"
                    for counter in (stats, sizes[group]):
                        counter["track_rows"] += 1
                        counter["matched"] += t["source"] == "full"
                        counter["with_6_joints"] += t["valid_joints"] >= 6
        require(all(next(stream, None) is None for stream in (detections, tracks, poses)), "Extra output")
    require(stats == Counter(summary["stats"]) and len(length) == summary["ids"], "Invalid totals")
    report = dict(frames=n, paired_scan_frames=scan_frames, track_ids=len(length),
                  ids_with_at_least_32_rows=sum(k >= 32 for k in length.values()),
                  stats=dict(stats), by_box_height_px={k: dict(v) for k, v in sizes.items()},
                  coco17_valid_counts=usable.tolist(), source_products=summary["sha256"],
                  scope="Integrity and coverage only. No identity, pose or action accuracy ground truth.")
    print(f"PASS frames={n} scan_pairs={scan_frames} IDs={len(length)} "
          f"tracks={stats['track_rows']} coverage={stats['with_6_joints']/max(1,stats['track_rows']):.2%}")
    print(report["by_box_height_px"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--output", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save", action="store_true", help="Write audit.json next to summary.json")
    args = p.parse_args()
    dest = args.output or args.root / "processed/semantic2d_visual_v1"
    if args.limit:
        dest = dest / f"smoke_{args.limit}"
    audit = verify(args.root, dest, args.limit)
    if args.save:
        write_json(dest / "audit.json", audit)
