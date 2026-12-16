"""Cache only the missing-box RTMO predictions on the verified Semantic2D RGB baseline."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from extract_semantic2d import decode, index, lock, read
from real_data import BASE, checksum, write_json

HERE = Path(__file__).resolve().parent
BLOCK = 64


def inputs(root, limit, verify_images=False):
    src = root / "processed/semantic2d_visual_v1"
    archive, meta, rows, _ = index(root, check_images=verify_images)
    cfg = read(src / "config.json")
    summary = read(src / "summary.json")
    if (cfg["source"] != meta or cfg["native_size"] != [640, 360] or cfg["joint_threshold"] != .3
            or cfg["pose_threshold"] != .7 or cfg["crop_recovery"] or cfg["lidar_fusion"]
            or summary["sha256"] != read(src / "audit.json")["source_products"]):
        raise ValueError("Expected verified full-frame Semantic2D baseline")
    for name, h in summary["sha256"].items():
        if checksum(src / name) != h:
            raise ValueError(f"Changed baseline: {name}")
    for name in ("recover_occluded_pose.py", "webots_pose_association.py", "prepare_safer_windows.py"):
        if checksum(HERE / name) != cfg["sha256"][name]:
            raise ValueError("Changed recovery implementation: " + name)
    with (src / "poses.jsonl").open(encoding="utf8") as fp:
        frames = [json.loads(line) for line in fp]
    if len(frames) != len(rows) or any(f["frame"] != i or f["rgb_ns"] != int(rows[i]["rgb_ns"])
            or f["scan_index"] != int(rows[i]["scan_index"]) for i, f in enumerate(frames)):
        raise ValueError("Unexpected baseline clock")
    frames = frames[:limit or None]
    config = dict(frames=len(frames), source=meta, baseline=summary["sha256"], block=BLOCK,
                  code_sha256=checksum(Path(__file__)), baseline_code_and_models=cfg["sha256"],
                  crop_score=.5, min_joints=6, joint_threshold=.3, min_size=[18, 38], padding=.12)
    return archive, rows, frames, config


def path_for(out, i):
    return out / "crops" / f"{i:06d}.json"


def predict(pose, image, person):
    from recover_occluded_pose import crop_candidate
    entry = dict(id=person["track_id"], keypoints=[], scores=[], inference_ms=0.)

    def capture(roi):
        started = perf_counter()
        k, s = pose.body(roi)
        entry["inference_ms"] = (perf_counter() - started) * 1000
        k = np.asarray(k).reshape(-1, 17, 2)
        s = np.asarray(s).reshape(-1, 17)
        s = np.where(np.isfinite(k).all(axis=-1) & np.isfinite(s), s, 0.)
        k = np.where(np.isfinite(k), k, 0.)
        entry.update(keypoints=k.tolist(), scores=s.tolist(), shape=list(roi.shape))
        return k, s

    _, entry["reason"] = crop_candidate(capture, image, person["box"], [], [])
    return entry


def collect(root, out, limit):
    archive, rows, frames, cfg = inputs(root, limit, True)
    (out / "crops").mkdir(exist_ok=True)
    config = out / "cache_config.json"
    if config.exists() and read(config) != cfg:
        raise ValueError("Incompatible cache. Use a new --output.")
    write_json(config, cfg)
    blocks = list(range(0, len(frames), BLOCK))
    pending = [i for i in blocks if not path_for(out, i).is_file()]
    if not pending:
        print("All crops cached", flush=True)
        return
    from prepare_safer_windows import CudaPose
    pose = CudaPose()
    pose.body.pose_model.score_thr = cfg["crop_score"]
    model = Path(pose.body.pose_model.session._model_path)
    runtime = dict(pose.info, weights=model.name, sha256=checksum(model))
    if cfg["baseline_code_and_models"].get(model.name) != runtime["sha256"]:
        raise ValueError("Different RTMO weights")
    if (out / "runtime.json").exists() and read(out / "runtime.json") != runtime:
        raise ValueError("Runtime changed")
    write_json(out / "runtime.json", runtime)
    started = perf_counter()
    calls = 0
    remaining = sum(min(BLOCK, len(frames)-i) for i in pending)
    with archive.open("rb") as stream:
        for first in pending:
            data = []
            for f in frames[first:first+BLOCK]:
                todo = [p for p in f["tracks"] if p["valid_joints"] < cfg["min_joints"]]
                candidates = []
                if todo:
                    image = decode(stream, rows[f["frame"]])
                    if image.shape != (360, 640, 3):
                        raise ValueError("Wrong image size")
                    candidates = [predict(pose, image, p) for p in todo]
                    calls += sum("shape" in c for c in candidates)
                data.append(dict(frame=f["frame"], candidates=candidates))
            path = path_for(out, first)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf8")
            tmp.replace(path)
            remaining -= len(data)
            done = len(frames)-remaining
            elapsed = perf_counter()-started
            write_json(out/"progress.json", dict(cached=done, total=len(frames), new_calls=calls,
                                                elapsed_s=elapsed))
            if done % 256 == 0 or first == pending[0] or not remaining:
                print(f"{done}/{len(frames)} frames, {calls} new crops, {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    folder = args.output or args.root / "results/semantic2d_crop_ablation_v1"
    if args.limit:
        folder = folder / f"smoke_{args.limit}"
    with lock(folder):
        collect(args.root, folder, args.limit)
