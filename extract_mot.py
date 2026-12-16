"""Run RF-DETR Nano, ByteTrack and full-frame RTMO on the local MOT pilot."""
import argparse
import csv
import json
import os
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

import cv2
import numpy as np

from real_data import BASE, checksum, safe_child, write_json


SEQUENCES = ("MOT17-02", "MOT17-11", "MOT20-01")
PRODUCTS = ("detections.csv", "trajectories.csv", "poses.jsonl")
PROJECT = Path(__file__).resolve().parent


@contextmanager
def lock(folder):
    """A second PyCharm terminal may inspect progress but must not write concurrently."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a+b") as fp:
        fp.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("Another extractor is running. Use --status.") from exc
        yield


def inspect_inputs(root, sequence):
    pilot = root / "processed/jrdb_alternative_pilot_v1"
    spec = json.loads((pilot / "manifest.json").read_text(encoding="utf8"))["tracking"][sequence]
    archive = safe_child(root, spec["archive"])
    index = pilot / sequence / "frames.csv"
    with index.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda row: int(row["frame"]))
    if [int(r["frame"]) for r in rows] != list(range(spec["frames"])) or spec["fps"] <= 0:
        raise ValueError(f"Invalid clock or frame index for {sequence}")
    return archive, index, rows, spec["fps"]


def decode(stream, row):
    stream.seek(int(row["offset"]))
    size = int(row["size"])
    data = stream.read(size)
    if len(data) != size or not data.startswith(b"\xff\xd8"):
        raise ValueError(f"Bad JPEG offset: {row['member']}")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Decode failed: {row['member']}")
    return image


class Models:
    def __init__(self):
        from prepare_safer_windows import CudaPose
        self.pose = CudaPose()
        from challenge_visual import setup_detector
        self.detector = setup_detector()
        self.pose.body.pose_model.score_thr = .7

    def predict(self, image):
        from rfdetr.assets.coco_classes import COCO_CLASSES
        pred = self.detector.predict(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), threshold=.1)
        people = np.array([COCO_CLASSES[int(c)] == "person" for c in pred.class_id], dtype=bool)
        kp, scores = self.pose.body(image)
        kp = np.asarray(kp, dtype=np.float32).reshape(-1, 17, 2)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1, 17)
        scores = np.where(np.isfinite(kp).all(axis=2) & np.isfinite(scores), scores, 0.)
        kp = np.where(np.isfinite(kp), kp, 0.)
        return dict(boxes=pred.xyxy[people], confidence=pred.confidence[people],
                    keypoints=kp, scores=scores, size=np.array(image.shape[:2]))


def observations(cache, stream, row, models):
    # Cache only sensor predictions. Replaying them rebuilds ByteTrack state causally.
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    item = models[0].predict(decode(stream, row))
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **item)
    tmp.replace(cache)
    return item


def associate(obs, tracker, frame, fps, writers, stats):
    import supervision as sv
    from recover_occluded_pose import full_matches
    from webots_pose_association import KEYPOINT_THRESHOLD

    det_csv, trk_csv, poses = writers
    boxes, conf = obs["boxes"], obs["confidence"]
    for box, score in zip(boxes, conf):
        det_csv.writerow([frame, float(score), *box.tolist()])
    stats["detections"] += len(boxes)
    stats["low_confidence"] += int((conf < .5).sum())
    detections = sv.Detections(xyxy=boxes, confidence=conf, class_id=np.ones(len(boxes), dtype=int))
    tracks = tracker.update(detections)
    pairs = [(int(t), b) for t, b in zip(tracks.tracker_id, tracks.xyxy) if t >= 0]
    valid = (obs["scores"] >= KEYPOINT_THRESHOLD).sum(axis=1) >= 4
    raw = {key: obs[key][valid] for key in ("keypoints", "scores")}
    matches = full_matches([b for _, b in pairs], raw)
    stats["raw_poses"] += int(valid.sum())
    stats["track_rows"] += len(pairs)
    stats["matched"] += len(matches)
    records = []
    for i, (tid, box) in enumerate(pairs):
        trk_csv.writerow([frame, tid, *box.tolist()])
        kp, scores = matches.get(i, (np.zeros((17, 2)), np.zeros(17)))
        mask = scores >= KEYPOINT_THRESHOLD
        count = int(mask.sum())
        stats["with_6_joints"] += int(count >= 6)
        records.append(dict(track_id=tid, box=box.tolist(), source="full" if i in matches else "missing",
                            keypoints=kp.tolist(), scores=scores.tolist(), mask=mask.astype(int).tolist(),
                            valid_joints=count))
    poses.write(json.dumps(dict(frame=frame, timestamp_s=frame/fps, tracks=records),
                           allow_nan=False, separators=(",", ":")) + "\n")


def extract(root, out, seq, models, limit):
    archive, index, rows, fps = inspect_inputs(root, seq)
    if limit:
        rows = rows[:limit]
    dst = out / seq
    cache = dst / "observations"
    cache.mkdir(parents=True, exist_ok=True)
    config = dict(sequence=seq, frames=len(rows), fps=fps, first_frame=0, coordinates="native xyxy pixels",
                  archive_sha256=checksum(archive), index_sha256=checksum(index),
                  code_sha256=checksum(Path(__file__)), detector="RF-DETR Nano", threshold=.1,
                  pose="RTMO-s CUDA full frame", pose_threshold=.7, joint_threshold=.3,
                  tracker="ByteTrack", crop_recovery=False)
    spec = dst / "config.json"
    if spec.exists():
        previous = json.loads(spec.read_text(encoding="utf8"))
        # The first run used identical inference settings, with lazy CUDA setup.
        if previous["code_sha256"] == "4234386be7db0f39e6f319f8075154135055ebf4f76a26f41af6790ff8a5c7db":
            previous["code_sha256"] = config["code_sha256"]
        if previous != config:
            raise RuntimeError(f"Different inputs or code at {dst}. Use a new --output directory.")
    else:
        write_json(spec, config)
    summary = dst / "summary.json"
    if summary.exists():
        result = json.loads(summary.read_text(encoding="utf8"))
        if all(checksum(dst / name) == result["sha256"][name] for name in PRODUCTS):
            print("Verified, skipping", seq, flush=True)
            return
        raise ValueError(f"Changed outputs at {dst}")
    # Replaying a cached frame imports rtmlib via full_matches. Load the isolated
    # CUDA runtime first, or rtmlib will bind to the default CPU runtime.
    if not models:
        models.append(Models())
    from association_variants import make_tracker
    tracker = make_tracker(fps)
    stats = Counter()
    started = time.monotonic()
    print(f"{seq}: {len(rows)} frames at {fps:g} Hz", flush=True)
    with ExitStack() as stack:
        stream = stack.enter_context(archive.open("rb"))
        files = [stack.enter_context((dst / (n + ".tmp")).open("w", encoding="utf8", newline=""))
                 for n in PRODUCTS]
        det, trk = csv.writer(files[0]), csv.writer(files[1])
        det.writerow(["frame", "confidence", "x1", "y1", "x2", "y2"])
        trk.writerow(["frame", "track_id", "x1", "y1", "x2", "y2"])
        for i, row in enumerate(rows):
            item = observations(cache / f"{i:06}.npz", stream, row, models)
            if i == 0:
                config_size = item["size"].tolist()
            if item["size"].tolist() != config_size:
                raise ValueError("Unexpected resolution change")
            associate(item, tracker, i, fps, (det, trk, files[2]), stats)
            n = i + 1
            if n == 1 or n % 25 == 0 or n == len(rows):
                elapsed = time.monotonic() - started
                print(f"{seq} {n}/{len(rows)} ({100*n/len(rows):.1f}%) "
                      f"tracks={stats['track_rows']} matched={stats['matched']} elapsed={elapsed:.1f}s",
                      flush=True)
    for name in PRODUCTS:
        (dst / (name + ".tmp")).replace(dst / name)
    result = dict(sequence=seq, frames=len(rows), fps=fps, height=config_size[0], width=config_size[1],
                  stats=dict(stats), sha256={name: checksum(dst / name) for name in PRODUCTS})
    write_json(summary, result)
    print("Completed", seq, dict(stats), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--output", type=Path, help="Output root, defaults to processed/mot_visual_v1")
    p.add_argument("--sequences", nargs="+", choices=SEQUENCES, default=SEQUENCES)
    p.add_argument("--limit", type=int, default=0, help="First N frames per sequence in separate smoke_N directory")
    p.add_argument("--status", action="store_true", help="Inspect cache and completion without loading models")
    args = p.parse_args()
    if args.limit < 0:
        p.error("--limit must be nonnegative")
    out = args.output or args.root / "processed/mot_visual_v1"
    if args.limit:
        out = out / f"smoke_{args.limit}"
    print("Output:", out, flush=True)
    if args.status:
        for seq in args.sequences:
            _, _, rows, _ = inspect_inputs(args.root, seq)
            total = min(len(rows), args.limit or len(rows))
            n = sum(1 for _ in (out / seq / "observations").glob("*.npz"))
            summary = out / seq / "summary.json"
            print(seq, f"{n}/{total} ({n / total:.1%})",
                  "completed" if summary.is_file() else "cached, incomplete" if n else "not started")
        return
    with lock(out):
        models = []
        for seq in args.sequences:
            extract(args.root, out, seq, models, args.limit)


if __name__ == "__main__":
    main()
