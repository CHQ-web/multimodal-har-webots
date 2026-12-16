"""Semantic2D RGB baseline. Use the full ROS clock and keep LiDAR out of inference."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import io
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from extract_mot import Models, PRODUCTS, associate, decode, lock
from real_data import BASE, checksum, write_json

HERE = Path(__file__).resolve().parent
BATCH = 8


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def index(root, check_images=True):
    folder = root / "processed/semantic2d_rgb_v1"
    meta = read(folder / "manifest.json")
    archive, frames = folder / "images.bin", folder / "frames.csv"
    pairs = root / "results/semantic2d_calibration_v1/pairs_scan_end.csv"
    if checksum(pairs) != meta["pairs_sha256"] or checksum(frames) != meta["index_sha256"]:
        raise ValueError("Changed RGB or pairing index")
    if check_images and checksum(archive) != meta["archive_sha256"]:
        raise ValueError("Changed JPEG archive")
    with frames.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    ts = np.array([int(r["rgb_ns"]) for r in rows], dtype=np.int64)
    if (len(rows) != meta["frames"] or any(int(r["frame"]) != i for i, r in enumerate(rows))
            or np.any(np.diff(ts) <= 0)):
        raise ValueError("Invalid ROS clock or ordering")
    return archive, meta, rows, round(1e9 / np.median(np.diff(ts)))


def predict(models, images):
    from rfdetr.assets.coco_classes import COCO_CLASSES
    preds = models.detector.predict([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in images],
                                    threshold=.1, include_source_image=False)
    if not isinstance(preds, list):
        preds = [preds]
    for image, pred in zip(images, preds, strict=True):
        person = np.array([COCO_CLASSES[int(c)] == "person" for c in pred.class_id], dtype=bool)
        kp, scores = models.pose.body(image)
        kp = np.asarray(kp, np.float32).reshape(-1, 17, 2)
        scores = np.asarray(scores, np.float32).reshape(-1, 17)
        scores = np.where(np.isfinite(kp).all(axis=2) & np.isfinite(scores), scores, 0.)
        yield dict(boxes=pred.xyxy[person], confidence=pred.confidence[person],
                   keypoints=np.where(np.isfinite(kp), kp, 0.), scores=scores)


def observations(cache, stream, rows, models):
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            for j in range(len(rows)):
                yield {k: z[f"{j}_{k}"] for k in ("boxes", "confidence", "keypoints", "scores")}
        return
    images = [decode(stream, r) for r in rows]
    if any(im.shape != (360, 640, 3) for im in images):
        raise ValueError("Expected native 640 x 360 images")
    items = list(predict(models, images))
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as fp:
        np.savez(fp, **{f"{j}_{k}": v for j, item in enumerate(items) for k, v in item.items()})
    tmp.replace(cache)
    yield from items


def track(item, tracker, row, fps, origin, writers, stats):
    det, trk, poses = writers
    buf = io.StringIO()
    i = int(row["frame"])
    associate(item, tracker, i, fps, (det, trk, buf), stats)
    record = json.loads(buf.getvalue())
    stamp = int(row["rgb_ns"])
    record.update(rgb_ns=stamp, arrival_ns=int(row["arrival_ns"]), scan_index=int(row["scan_index"]),
                  timestamp_s=(stamp-origin)/1e9)
    poses.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    stats["frames_with_tracks"] += bool(record["tracks"])
    stats["frames_with_6_joints"] += any(p["valid_joints"] >= 6 for p in record["tracks"])
    return [p["track_id"] for p in record["tracks"]]


def extract(root, dst, limit):
    if not (root / "processed/semantic2d_rgb_v1/manifest.json").exists():
        subprocess.run([str(root / "tools/ros/Scripts/python.exe"), "-B", str(HERE / "semantic2d_rgb.py"),
                        "--root", str(root)], check=True)
    archive, meta, rows, fps = index(root)
    rows = rows[:limit or None]
    n = len(rows)
    cache = dst / "observations"
    cache.mkdir(exist_ok=True)
    files = [Path(__file__), HERE / "extract_mot.py", HERE / "association_variants.py",
             HERE / "recover_occluded_pose.py", HERE / "webots_pose_association.py",
             HERE / "prepare_safer_windows.py", HERE / "challenge_visual.py",
             Path.home()/".roboflow/models/rf-detr-nano.pth",
             Path.home()/".cache/rtmlib/hub/checkpoints/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.onnx"]
    cfg = dict(source=meta, frames=n, tracker_fps=fps, batch=BATCH, tracker="ByteTrack",
               detector="RF-DETR Nano", threshold=.1, pose="RTMO-s full frame CUDA", pose_threshold=.7,
               joint_threshold=.3, native_size=[640, 360], lidar_fusion=False, crop_recovery=False,
               sha256={p.name: checksum(p) for p in files})
    path = dst / "config.json"
    if path.exists() and read(path) != cfg:
        raise ValueError("Changed model or input. Select a new --output.")
    write_json(path, cfg)
    if (dst / "summary.json").exists():
        receipt = read(dst / "summary.json")["sha256"]
        if not all(checksum(dst / f) == receipt[f] for f in PRODUCTS):
            raise ValueError("Changed products")
        print("Already completed", dst)
        return
    models = Models()
    from association_variants import make_tracker
    tracker = make_tracker(fps)
    stats, ids = Counter(), set()
    start = time.monotonic()
    origin = int(rows[0]["rgb_ns"])
    print(f"Semantic2D: {n} frames, ByteTrack nominal {fps} Hz, original ROS timestamps", flush=True)
    with ExitStack() as context:
        stream = context.enter_context(archive.open("rb"))
        handles = [context.enter_context((dst / (name+".tmp")).open("w", newline="", encoding="utf8"))
                   for name in PRODUCTS]
        det, trk = csv.writer(handles[0]), csv.writer(handles[1])
        det.writerow(["frame", "confidence", "x1", "y1", "x2", "y2"])
        trk.writerow(["frame", "track_id", "x1", "y1", "x2", "y2"])
        for first in range(0, n, BATCH):
            chunk = rows[first:first+BATCH]
            items = observations(cache / f"{first:06d}.npz", stream, chunk, models)
            for row, item in zip(chunk, items, strict=True):
                ids.update(track(item, tracker, row, fps, origin, (det, trk, handles[2]), stats))
            done = first + len(chunk)
            if first == 0 or done % 128 == 0 or done == n:
                for handle in handles:
                    handle.flush()
                elapsed = time.monotonic() - start
                state = dict(done=done, frames=n, ids=len(ids), stats=dict(stats), elapsed_s=elapsed,
                             eta_s=round(elapsed*(n-done)/done))
                write_json(dst / "progress.json", state)
                print(f"{done}/{n} ({done/n:.1%}) IDs={len(ids)} tracks={stats['track_rows']} "
                      f"matched={stats['matched']} elapsed={elapsed:.1f}s ETA={state['eta_s']}s", flush=True)
    for name in PRODUCTS:
        (dst / (name+".tmp")).replace(dst / name)
    state.update(gpu=models.pose.info, sequence=meta["sequence"], tracker_fps=fps,
                 duration_s=(int(rows[-1]["rgb_ns"])-origin)/1e9,
                 sha256={name: checksum(dst / name) for name in PRODUCTS})
    write_json(dst / "summary.json", state)
    print("Completed", dst, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be non-negative")
    folder = args.output or args.root / "processed/semantic2d_visual_v1"
    if args.limit:
        folder = folder / f"smoke_{args.limit}"
    if args.status:
        summary = folder / "summary.json"
        progress = folder / "progress.json"
        print(folder)
        print("Completed" if summary.exists() else "Last checkpoint (not proof of a live process)")
        print(read(summary) if summary.exists() else read(progress) if progress.exists() else "No checkpoint yet")
    else:
        with lock(folder):
            extract(args.root, folder, args.limit)
