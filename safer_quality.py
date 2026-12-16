"""Reconcile SAFER development windows with the original split lists and annotations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from real_data import (BASE, CLASSES, REPO, SPLITS, assign_splits, checksum, match_views,
                       normal_id, pose_root, safe_child, segments, table, verify, write_json)

JOINTS = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
          "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
          "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
STRIDE = {"train": 8, "validation": 16}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def schedule(spans, stride):
    times = {}
    for a, b, label in spans:
        for end in range((a+39)//40+31, b//40, stride):
            require(end not in times and 0 <= label < 3, "Ambiguous label or time")
            times[end] = label
    return times


def sources(root, verify_videos):
    base = root/"datasets/SAFER_Activities"
    manifest = root/"manifests/safer_pilot.json"
    plan = read(manifest)
    catalog = read(root/"manifests/safer_public_metadata.json")
    require(catalog["id"] == REPO and catalog["sha"] == plan["revision"]
            and tuple(plan["classes"]) == CLASSES, "Wrong SAFER release or classes")
    items = {f["rfilename"]: f for f in catalog["siblings"]}
    views = match_views(items)
    for key in SPLITS:
        verify(base/key, items[key])
    assign_splits(views, *[{normal_id(s) for s in (base/k).read_text(encoding="utf-8-sig").splitlines()
                            if s.strip()} for k in SPLITS])
    official = {v["video"]:v for v in views}
    scenes, recordings = {}, set()
    for v in plan["videos"]:
        ref = official[v["video"]]
        require(v["available"] and v["split"] in STRIDE and v["role"] == "in_lab"
                and all(ref[k] == v[k] for k in ref), "Wrong subject, recording or split")
        require(v["recording"] not in recordings, "Repeated recording")
        recordings.add(v["recording"])
        label = safe_child(base, v["annotation"])
        video = safe_child(base, v["video"])
        verify(label, items[v["annotation"]])
        require(segments(label) == v["intervals"], "Annotation intervals differ")
        require(video.stat().st_size == v["bytes"], "Video size mismatch")
        if verify_videos:
            verify(video, items[v["video"]])
        scene = f"safer_{v['split']}_{video.stem}"
        scenes[scene] = dict(v, path=video, schedule=schedule(v["intervals"], STRIDE[v["split"]]))
    return checksum(manifest), scenes


def check_features(x, m):
    require(x.shape == (len(x), 32, 17, 4) and m.shape == (len(x), 32, 5)
            and x.dtype == m.dtype == np.float32, "Wrong feature layout")
    require(np.isfinite(x).all() and np.isfinite(m).all(), "Nonfinite features")
    require(np.isin(x[..., 3], [0, 1]).all() and np.isin(m[..., 4], [0, 1]).all(), "Invalid mask")
    visible, observed = x[..., 3] == 1, m[..., 4] == 1
    require(not (visible & ~observed[..., None]).any() and not x[~visible].any(), "Invalid padding")
    require(((x[..., 2] >= .3) == visible).all() and (x[..., 2] <= 1).all(), "Invalid confidence")
    require((m[..., 2:4] > 0).all() and (m[..., 2:4] <= 1).all()
            and (np.abs(m[..., :2]) <= 1).all() and not m[:, 0, :2].any(), "Invalid motion")
    require(observed[:, [0, -1]].all() and (observed.sum(1) >= 26).all()
            and np.lib.stride_tricks.sliding_window_view(observed, 4, axis=1).any(-1).all(),
            "Invalid tracking gap")
    good = (visible.sum(2) >= 6).sum(1)
    require((good >= 16).all(), "Insufficient valid skeleton frames")
    return good


def audit(root, verify_videos=False):
    digest, scenes = sources(root, verify_videos)
    folder = pose_root(root, "cuda")/digest[:16]
    meta = read(folder/"windows.json")
    require(meta["pilot_sha256"] == digest and tuple(meta["classes"]) == CLASSES and
            meta["source"] == "SAFER only" and not meta["test_used"] and meta["fps"] == 25
            and meta["window_frames"] == 32 and meta["pose_device"] == "cuda"
            and meta["rtmo"]["provider"] == "CUDAExecutionProvider", "Wrong data configuration")
    result = dict(folder=str(folder), manifest_sha256=digest, windows_sha256=checksum(folder/"windows.json"),
                  classes=CLASSES, test_used=False, raw_video_hashes_checked=verify_videos,
                  splits={}, extraction_rejections=meta["rejected"])
    arrays, people, flags, videos = {}, [], [], []
    used, features, counts = set(), set(), Counter()
    for split in STRIDE:
        path = folder/f"{split}.npz"
        info = meta["splits"][split]
        require(checksum(path) == info["sha256"], f"Changed {path}")
        with np.load(path, allow_pickle=False) as z:
            d = arrays[split] = {k: z[k] for k in ("X","motion","y","track","end","scene","subject")}
        x, m, y = d["X"], d["motion"], d["y"]
        good = check_features(x, m)
        require(len(x) == len(y) == info["samples"] and y.dtype == np.int64
                and all(d[k].shape == (len(y),) for k in ("y","track","end","scene","subject"))
                and set(y) == {0,1,2} and np.bincount(y).tolist() == info["by_class"]
                and d["track"].dtype.kind in "iu" and d["end"].dtype.kind in "iu"
                and (d["track"] >= 0).all(), "Invalid labels or metadata")
        subjects = set(d["subject"])
        require(not used.intersection(subjects), "Subject leakage")
        used.update(subjects)
        unique, hashes = set(), set()
        extent = np.abs(x[..., :2]).max(axis=(1,2,3))
        for i, (scene, end, subject) in enumerate(zip(d["scene"], d["end"], d["subject"])):
            v = scenes[scene]
            require(v["split"] == split and subject == v["subject"] and v["schedule"].get(end) == y[i],
                    f"Wrong split, source, stride or annotation: {split} {i}")
            require((scene, end) not in unique, "Duplicate source window")
            unique.add((scene, end))
            counts[scene] += 1
            hashes.add(hashlib.sha256(x[i].tobytes()+m[i].tobytes()).digest())
            if extent[i] > 1 or good[i] < 32 or not m[i,:,4].all():
                flags.append(dict(split=split, index=i, scene=scene, track=int(d["track"][i]),
                                  label=CLASSES[y[i]], end_ms=int(end)*40, pose_frames=int(good[i]),
                                  missing_boxes=int(32-m[i,:,4].sum()), max_abs_xy=float(extent[i])))
        require(not hashes.intersection(features), "Identical features in both splits")
        features.update(hashes)
        for pid in sorted(subjects):
            values = np.bincount(y[d["subject"] == pid], minlength=3)
            people.append(dict(split=split, subject=pid, total=int(values.sum()), **dict(zip(CLASSES, values))))
        result["splits"][split] = dict(windows=len(y), subjects=len(subjects), videos=len(set(d["scene"])),
            by_class=info["by_class"], sha256=info["sha256"], duplicate_features=len(y)-len(hashes),
            missing_joint_pct=float(100*(1-x[...,3].mean(dtype=float))),
            joint_missing_pct=dict(zip(JOINTS, (100*(1-x[...,3].mean(axis=(0,1),dtype=float))).tolist())),
            windows_with_box_gaps=int((m[...,4].sum(1)<32).sum()),
            windows_with_incomplete_pose_frames=int((good<32).sum()), extreme_xy_windows=int((extent>1).sum()),
            largest_subject_share_pct={k:float(100*max(r[k] for r in people if r["split"]==split)
                                                 /info["by_class"][i]) for i,k in enumerate(CLASSES)})
    for scene, v in scenes.items():
        videos.append(dict(scene=scene, subject=v["subject"], split=v["split"],
                           candidates=len(v["schedule"]), accepted=counts[scene]))
    result["no_windows"] = [r for r in videos if not r["accepted"]]
    result["candidates"] = sum(r["candidates"] for r in videos)
    require(result["candidates"] == sum(counts.values()) + sum(meta["rejected"].values()),
            "Candidate and rejected counts disagree")
    result["checks_passed"] = True
    return result, arrays, scenes, dict(subjects=people, videos=videos, review=flags)


def save(out, report, tables):
    write_json(out/"quality.json", report)
    for name, rows in tables.items():
        if rows:
            table(out/f"{name}.csv", rows, list(rows[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-videos", action="store_true", help="Hash development MP4 files as well")
    args = parser.parse_args()
    report, _, _, tables = audit(args.root, args.verify_videos)
    out = args.output or args.root/"results/safer_quality_v1"/report["manifest_sha256"][:16]
    save(out, report, tables)
    print("PASS", out, flush=True)
    for name, split in report["splits"].items():
        print(name, split["subjects"], "subjects", split["windows"], "windows", split["by_class"])
    print("Videos without windows", len(report["no_windows"]))
