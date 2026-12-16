"""Collect one shared set of RTMO crop predictions, without opening MOT labels."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from extract_mot import decode, inspect_inputs
from real_data import checksum, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inputs(root, name):
    archive, index, frames, fps = inspect_inputs(root, name)
    source = root / "processed/mot_visual_v1" / name
    config = read(source / "config.json")
    result = read(source / "summary.json")
    for key, path in (("archive_sha256", archive), ("index_sha256", index)):
        if checksum(path) != config[key]:
            raise ValueError(f"Changed input {path}")
    for key in ("poses.jsonl", "trajectories.csv"):
        if checksum(source / key) != result["sha256"][key]:
            raise ValueError(f"Modified {key}")
    with (source / "poses.jsonl").open(encoding="utf8") as f:
        records = [json.loads(line) for line in f]
    if (len(records) != len(frames) or config["fps"] != fps or
            any(row["frame"] != i for i,row in enumerate(records))):
        raise ValueError("Timeline mismatch")
    if config["joint_threshold"] != .3 or config["crop_recovery"]:
        raise ValueError("Expected the original full-frame baseline")
    return archive, frames, records, result


def filename(folder, index):
    return folder / "crops" / f"{index:06d}.json"


def collect(root, out, name, models, limit=0):
    archive, frames, records, baseline = inputs(root, name)
    if limit:
        records = records[:limit]
    folder = out / name
    (folder / "crops").mkdir(parents=True, exist_ok=True)
    cfg = dict(sequence=name, frames=len(records), baseline=baseline["sha256"],
               pose="RTMO-s 640x640", backend="CUDAExecutionProvider", crop_threshold=.5,
               baseline_threshold=.7, joint_threshold=.3, min_joints=6,
               min_size=[18,38], padding=.12, collector=checksum(Path(__file__)),
               crop_impl=checksum(Path(__file__).with_name("recover_occluded_pose.py")))
    path = folder / "cache_config.json"
    if path.exists() and read(path) != cfg:
        raise ValueError(f"Incompatible cache in {folder}. Select another --output.")
    if not path.exists():
        write_json(path, cfg)
    remaining = [i for i in range(len(records)) if not filename(folder,i).is_file()]
    if not remaining:
        print(name, "predictions cached", flush=True)
        return
    if not models:
        from prepare_safer_windows import CudaPose
        pose = CudaPose()
        pose.body.pose_model.score_thr = .5
        models.append(pose)
    from recover_occluded_pose import crop_candidate
    pose = models[0]
    session = pose.body.pose_model.session
    weights = Path(session._model_path)
    runtime = dict(pose.info, checkpoint=weights.name, sha256=checksum(weights))
    if (folder / "runtime.json").exists() and read(folder / "runtime.json") != runtime:
        raise ValueError("Runtime or weights differ from interrupted run")
    write_json(folder / "runtime.json", runtime)
    print(name, len(remaining), "frames to process", flush=True)
    start = perf_counter()
    calls = 0
    with archive.open("rb") as f:
        for count,i in enumerate(remaining, 1):
            todo = [p for p in records[i]["tracks"] if p["valid_joints"] < 6]
            data = []
            if todo:
                frame = decode(f, frames[i])
                for p in todo:
                    entry = dict(id=p["track_id"], keypoints=[], scores=[], inference_ms=0.)

                    def capture(roi):
                        t0 = perf_counter()
                        k,s = pose.body(roi)
                        entry["inference_ms"] = (perf_counter()-t0)*1000
                        k = np.asarray(k).reshape(-1,17,2)
                        s = np.asarray(s).reshape(-1,17)
                        s = np.where(np.isfinite(k).all(axis=-1) & np.isfinite(s),s,0.)
                        k = np.where(np.isfinite(k),k,0.)
                        entry.update(keypoints=k.tolist(), scores=s.tolist(), shape=list(roi.shape))
                        return k,s

                    # Let the project's own crop function define rounding and border clipping.
                    _, reason = crop_candidate(capture, frame, p["box"], [], [])
                    entry["reason"] = reason
                    calls += int("shape" in entry)
                    data.append(entry)
            target = filename(folder,i)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(frame=i,candidates=data),allow_nan=False,
                                      separators=(",",":")),encoding="utf8")
            tmp.replace(target)
            if count == 1 or count % 25 == 0 or count == len(remaining):
                elapsed = perf_counter()-start
                print(f"{name} {len(records)-len(remaining)+count}/{len(records)} "
                      f"new_crops={calls} elapsed={elapsed:.1f}s ETA={(len(remaining)-count)*elapsed/count:.0f}s",
                      flush=True)
