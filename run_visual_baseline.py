"""Run Baseline A visual feature extraction on validated train/validation scenes.

The held-out test split is deliberately excluded. No LiDAR or ground-truth
identities are supplied to the detector/tracker/pose association pipeline.
"""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
import subprocess
import time

import cv2


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA = ROOT / "data/simulation"
PYTHON = ROOT / ".venv/Scripts/python.exe"
POSE_PYTHON = ROOT / ".venv-pose/Scripts/python.exe"
STAGES = ("tracking", "pose", "association")
SCRIPTS = {
    "tracking": (PYTHON, ROOT / "webots_tracking.py"),
    "pose": (POSE_PYTHON, ROOT / "webots_pose.py"),
    "association": (PYTHON, ROOT / "webots_pose_association.py"),
}
OUTPUT_NAMES = {
    "tracking": ("detections.csv", "trajectories.csv", "tracked_video.mp4"),
    "pose": ("pose_raw.jsonl", "pose_video.mp4"),
    "association": ("keypoints.csv", "associations.csv"),
}
MODEL_FILES = {
    "tracking": Path.home() / ".roboflow/models/rf-detr-nano.pth",
    "pose": Path.home() / ".cache/rtmlib/hub/checkpoints/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.onnx",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path, columns):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required CSV columns: {path}")
        return list(reader)


def validate_video(path, frames, fps, width, height):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - fps) > 0.05:
            raise ValueError(f"Invalid video or FPS: {path}")
        count = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if image.shape[:2] != (height, width):
                raise ValueError(f"Unexpected frame dimensions: {path}")
            count += 1
        if count != frames:
            raise ValueError(f"{path}: expected {frames} decoded frames, got {count}")
    finally:
        capture.release()


def track_pairs(folder, frames):
    tracks = read_csv(folder / "tracking/trajectories.csv", ("frame", "track_id", "x1", "y1", "x2", "y2"))
    pairs = [(int(row["frame"]), int(row["track_id"])) for row in tracks]
    if len(set(pairs)) != len(pairs) or any(not 1 <= frame <= frames or tid < 0 for frame, tid in pairs):
        raise ValueError("Duplicate or out-of-range track records.")
    return set(pairs)


def expected_timestamps(scene_dir, frames):
    timestamps = {}
    for row in read_csv(scene_dir / "ground_truth.csv", ("frame", "timestamp")):
        frame, timestamp = int(row["frame"]), float(row["timestamp"])
        if frame in timestamps and timestamps[frame] != timestamp:
            raise ValueError(f"Inconsistent timestamp for frame {frame}")
        timestamps[frame] = timestamp
    if set(timestamps) != set(range(1, frames + 1)):
        raise ValueError("Missing simulation timestamps.")
    return timestamps


def validate_artifacts(scene, stage, frames, meta):
    folder = RESULTS / scene
    out = folder / stage
    for filename in OUTPUT_NAMES[stage]:
        if not (out / filename).is_file() or (out / filename).stat().st_size == 0:
            raise ValueError(f"Missing or empty output: {out / filename}")
    fps, width, height = float(meta["fps"]), int(meta["width"]), int(meta["height"])

    if stage == "tracking":
        detections = read_csv(out / "detections.csv", ("frame", "confidence", "x1", "y1", "x2", "y2"))
        detection_frames = {int(row["frame"]) for row in detections}
        if any(not 1 <= frame <= frames for frame in detection_frames):
            raise ValueError("Detection frame out of range.")
        pairs = track_pairs(folder, frames)
        validate_video(out / "tracked_video.mp4", frames, fps, width, height)
        return {"frames": frames, "detections": len(detections), "detected_frames": len(detection_frames),
                "track_records": len(pairs), "tracked_frames": len({frame for frame, _ in pairs})}

    if stage == "pose":
        with (out / "pose_raw.jsonl").open(encoding="utf-8") as file:
            poses = [json.loads(line) for line in file if line.strip()]
        if [row["frame"] for row in poses] != list(range(1, frames + 1)):
            raise ValueError("Pose output does not contain every frame in order.")
        timestamps = expected_timestamps(DATA / scene, frames)
        for row in poses:
            if abs(float(row["timestamp"]) - timestamps[row["frame"]]) > 1e-8:
                raise ValueError("Pose timestamp mismatch.")
            if row.get("image_source") != "webots_raw_png":
                raise ValueError("Pose was not extracted from original Webots RGB frames.")
            if len(row["keypoints"]) != len(row["scores"]) or any(
                len(kp) != 17 or len(score) != 17 or any(len(joint) != 2 for joint in kp)
                for kp, score in zip(row["keypoints"], row["scores"])
            ):
                raise ValueError("Invalid COCO-17 pose array.")
        validate_video(out / "pose_video.mp4", frames, fps, width, height)
        return {"frames": len(poses), "frames_with_pose": sum(bool(row["keypoints"]) for row in poses),
                "pose_records": sum(len(row["keypoints"]) for row in poses)}

    pairs = track_pairs(folder, frames)
    associations = read_csv(out / "associations.csv", ("frame", "track_id", "pose_index", "iou", "matched"))
    keys = [(int(row["frame"]), int(row["track_id"])) for row in associations]
    if len(keys) != len(pairs) or set(keys) != pairs:
        raise ValueError("Association records do not correspond to tracker records.")
    used_poses = [(int(row["frame"]), int(row["pose_index"])) for row in associations if row["matched"] == "1"]
    if len(set(used_poses)) != len(used_poses):
        raise ValueError("A pose was assigned to multiple tracks in the same frame.")
    joints = read_csv(out / "keypoints.csv", ("frame", "track_id", "joint_id", "x", "y", "confidence", "valid"))
    joint_keys = [(int(row["frame"]), int(row["track_id"]), int(row["joint_id"])) for row in joints]
    expected = {(frame, tid, joint) for frame, tid in pairs for joint in range(17)}
    if len(joint_keys) != len(expected) or set(joint_keys) != expected:
        raise ValueError("Incomplete or duplicate track-aligned joints.")
    return {"track_records": len(pairs), "matched_records": len(used_poses),
            "joint_records": len(joints), "valid_joints": sum(row["valid"] == "1" for row in joints)}


def runtime_metadata():
    """Record the actual configured environments and existing model weights once per batch."""
    environments = {}
    for name, python in (("tracking", PYTHON), ("pose", POSE_PYTHON)):
        freeze = subprocess.check_output([str(python), "-m", "pip", "freeze"], cwd=ROOT, text=True)
        environments[name] = {"python": str(python), "packages": freeze.splitlines(),
                              "packages_sha256": hashlib.sha256(freeze.encode("utf-8")).hexdigest()}
    models = {}
    for stage, checkpoint in MODEL_FILES.items():
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Expected cached checkpoint missing: {checkpoint}")
        models[stage] = {"path": str(checkpoint), "sha256": sha256(checkpoint)}
    return {"environments": environments, "models": models}


def input_hashes(entry, stage, runtime):
    scene = entry["scene"]
    scene_dir = DATA / scene
    folder = RESULTS / scene
    paths = [SCRIPTS[stage][1], scene_dir / "metadata.json", scene_dir / "video.mp4"]
    if stage == "pose":
        # Only the timestamp column is read by the pose extractor.
        paths.append(scene_dir / "ground_truth.csv")
    elif stage == "association":
        paths.extend([folder / "tracking/trajectories.csv", folder / "pose/pose_raw.jsonl"])
    result = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    if stage == "pose":
        rgb_digest = hashlib.sha256()
        for frame in range(1, entry["frames"] + 1):
            image = scene_dir / "rgb" / f"{frame:04d}.png"
            rgb_digest.update(f"{image.name}:{sha256(image)}\n".encode("utf-8"))
        result["raw_rgb_sequence_sha256"] = rgb_digest.hexdigest()
    environment = "pose" if stage == "pose" else "tracking"
    result["environment_sha256"] = runtime["environments"][environment]["packages_sha256"]
    if stage in runtime["models"]:
        result["checkpoint_sha256"] = runtime["models"][stage]["sha256"]
    return result


def check_complete(entry, stage, meta, runtime):
    scene = entry["scene"]
    out = RESULTS / scene / stage
    receipt = out / "batch_receipt.json"
    if not receipt.is_file():
        return None
    try:
        details = json.loads(receipt.read_text(encoding="utf-8"))
        if details.get("inputs") != input_hashes(entry, stage, runtime):
            return None
        if details.get("outputs") != {name: sha256(out / name) for name in OUTPUT_NAMES[stage]}:
            return None
        return validate_artifacts(scene, stage, entry["frames"], meta)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def archive_incomplete(scene, stage, run_id):
    folder = RESULTS / scene
    source = (folder / stage).resolve()
    # Valid earlier experiments with receipts are preserved as history, not
    # labelled incomplete. Truly partial outputs retain their own archive.
    category = "_history" if (source / "batch_receipt.json").is_file() else "_incomplete"
    archive = (folder / category / f"{stage}_{run_id}").resolve()
    base = folder.resolve()
    if not base.is_relative_to(RESULTS.resolve()) or source.parent != base or not archive.is_relative_to(base) or archive.exists():
        raise RuntimeError("Unsafe or conflicting archive path.")
    archive.parent.mkdir(parents=True, exist_ok=True)
    source.rename(archive)
    print(f"Preserved previous output at {archive}", flush=True)


def run_stage(entry, stage, meta, run_id, retry_incomplete, runtime):
    scene = entry["scene"]
    out = RESULTS / scene / stage
    reused = check_complete(entry, stage, meta, runtime)
    if reused is not None:
        print(f"  SKIP {stage}: verified prior output", flush=True)
        return {"stage": stage, "status": "reused", **reused}

    if out.exists() and any(out.iterdir()):
        if not retry_incomplete:
            raise RuntimeError(f"Existing unverified or stale output: {out}. Use --retry-incomplete to archive it before retrying.")
        archive_incomplete(scene, stage, run_id)

    inputs = input_hashes(entry, stage, runtime)
    python, script = SCRIPTS[stage]
    log_dir = RESULTS / scene / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{stage}_{run_id}.log"
    started = time.perf_counter()
    print(f"  RUN  {stage} | log: {log.name}", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    with log.open("w", encoding="utf-8") as file:
        proc = subprocess.run([str(python), "-u", str(script), "--scene", scene], cwd=ROOT,
                              env=env, stdout=file, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"{stage} exited with code {proc.returncode}. See {log}")

    metrics = validate_artifacts(scene, stage, entry["frames"], meta)
    receipt = {
        "scene": scene, "stage": stage, "run_id": run_id, "inputs": inputs,
        "outputs": {name: sha256(out / name) for name in OUTPUT_NAMES[stage]},
        "artifact_counts": metrics, "elapsed_seconds_including_validation": time.perf_counter() - started,
    }
    (out / "batch_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"  PASS {stage}: {metrics}", flush=True)
    return {"stage": stage, "status": "completed", **metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation", "pilot", "test"), action="append",
                        help="Default: train and validation. Test requires a frozen protocol.")
    parser.add_argument("--frozen-protocol", type=Path, help="Required for explicit held-out test inference.")
    parser.add_argument("--scene", action="append", help="Optional scene IDs within the selected splits.")
    parser.add_argument("--dry-run", action="store_true", help="List selected scenes and commands without inference.")
    parser.add_argument("--retry-incomplete", action="store_true", help="Archive stale/partial output before retrying.")
    args = parser.parse_args()
    splits = args.split or ["train", "validation"]
    frozen = None
    if "test" in splits:
        if splits != ["test"] or args.frozen_protocol is None:
            parser.error("Test must be run separately with --split test --frozen-protocol PATH")
        frozen = json.loads(args.frozen_protocol.read_text(encoding="utf-8"))
        if not frozen.get("test_tuning_prohibited") or frozen.get("group") != "A_standard_visual_ByteTrack":
            raise RuntimeError("Invalid Baseline A frozen protocol")
        if sha256(Path(frozen["checkpoint"])) != frozen["checkpoint_sha256"]:
            raise RuntimeError("Frozen classifier checkpoint changed")
        if sha256(DATA / "dataset_manifest.json") != frozen["manifest_sha256"]:
            raise RuntimeError("Frozen dataset manifest changed")
        for filename, expected in frozen["source_sha256"].items():
            if sha256(ROOT / filename) != expected:
                raise RuntimeError(f"Frozen source changed: {filename}")
    manifest = json.loads((DATA / "dataset_manifest.json").read_text(encoding="utf-8"))
    entries = [entry for entry in manifest["sequences"] if entry["split"] in splits and
               (not args.scene or entry["scene"] in args.scene)]
    entries.sort(key=lambda entry: (splits.index(entry["split"]), entry["scene"]))
    if not entries or (args.scene and set(args.scene) != {entry["scene"] for entry in entries}):
        parser.error("No matching validated scenes, or requested scene not in the chosen splits.")
    if any(entry["state"] != "structural_QA_pass" for entry in entries):
        raise RuntimeError("All selected sequences must pass structural QA before processing.")
    if frozen is not None and any(entry["scene"] not in frozen["test_scenes"] for entry in entries):
        raise RuntimeError("Scene not included in frozen test protocol")
    if any(Path(entry["scene"]).name != entry["scene"] for entry in entries):
        raise RuntimeError("Invalid manifest scene ID.")
    for python, script in SCRIPTS.values():
        if not python.is_file() or not script.is_file():
            raise FileNotFoundError(f"Required interpreter/script missing: {python}, {script}")

    print(f"Baseline A: {len(entries)} sequences | {sum(e['frames'] for e in entries)} frames | {dict(Counter(e['split'] for e in entries))}", flush=True)
    if args.dry_run:
        for entry in entries:
            print(f"{entry['split']:10} {entry['scene']} -> tracking, pose, association")
        print("Dry run: no inference or result files created.")
        return

    runtime = runtime_metadata()
    if frozen is not None and runtime != frozen["runtime"]:
        raise RuntimeError("Model checkpoints or runtime environments differ from the frozen protocol")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    batch_dir = RESULTS / "visual_baseline"
    batch_dir.mkdir(parents=True, exist_ok=True)
    report_path = batch_dir / f"batch_{run_id}.json"
    report = {"run_id": run_id, "splits": splits, "runtime": runtime, "scenes": [], "status": "running"}
    try:
        for index, entry in enumerate(entries, 1):
            scene = entry["scene"]
            print(f"[{index}/{len(entries)}] {scene}", flush=True)
            scene_dir = DATA / scene
            # Confirm the immutable observation/annotation files match capture QA receipts.
            for filename in ("video.mp4", "metadata.json", "ground_truth.csv"):
                if sha256(scene_dir / filename) != entry["summary"]["sha256"][filename]:
                    raise RuntimeError(f"Input checksum mismatch: {scene_dir / filename}")
            meta = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8"))
            record = {"scene": scene, "split": entry["split"], "stages": []}
            report["scenes"].append(record)
            for stage in STAGES:
                record["stages"].append(run_stage(entry, stage, meta, run_id, args.retry_incomplete, runtime))
                report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["status"] = "completed"
    except BaseException as error:
        report["status"] = "interrupted_or_failed"
        report["error"] = str(error)
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Batch report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
