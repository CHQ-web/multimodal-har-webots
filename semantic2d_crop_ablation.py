"""Replay the MOT crop intervention on paired Semantic2D trajectories. No GT is assumed."""
import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from mot_crop_ablation import export, recover
from semantic2d_crop_cache import BASE, BLOCK, collect, inputs, lock, path_for, read
from real_data import checksum, write_json


def validate(a, t):
    if a["track_id"] != t["track_id"] or a["box"] != t["box"]:
        raise ValueError("Trajectory changed")
    if a == t:
        return
    k, s = np.asarray(t["keypoints"]), np.asarray(t["scores"])
    if (a["valid_joints"] >= 6 or t["source"] != "crop" or k.shape != (17, 2) or s.shape != (17,)
            or not np.isfinite(k).all() or not np.isfinite(s).all()
            or (s >= .3).tolist() != t["mask"] or not sum(t["mask"]) == t["valid_joints"] >= 6):
        raise ValueError("Invalid replacement")
    x, y, u, v = t["box"]
    good = k[s >= .3]
    if not ((good >= [x, y]) & (good <= [u, v])).all():
        raise ValueError("Crop joints outside track")


def near_duplicate(a, b):
    # Post-hoc diagnostic independent of the selection code's box-IoU calculations.
    if min(a["valid_joints"], b["valid_joints"]) < 6:
        return False
    common = np.logical_and(a["mask"], b["mask"])
    if common.sum() < 4:
        return False
    h = min(t["box"][3] - t["box"][1] for t in (a, b))
    dist = np.linalg.norm((np.asarray(a["keypoints"])-np.asarray(b["keypoints"]))[common], axis=1)
    return bool(np.median(dist) <= .1*h)


def audit(f, groups, candidates):
    by_id = {c["id"]: c for c in candidates}
    flags = {g: set() for g in groups}
    overlaps = set()
    for i, j in combinations(range(len(groups["A"])), 2):
        a, b = (groups["A"][k]["box"] for k in (i, j))
        if min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1]):
            continue
        overlaps.update([i, j])
        for g, tracks in groups.items():
            if near_duplicate(tracks[i], tracks[j]):
                flags[g].update([i, j])
    for i, (a, b, c) in enumerate(zip(*(groups[g] for g in "ABC"), strict=True)):
        validate(a, b)
        validate(a, c)
        if b["valid_joints"] < 6 and c != b:
            raise ValueError("C introduced a candidate not available in B")
        entry = by_id.get(a["track_id"], {})
        h = a["box"][3]-a["box"][1]
        decision = ("filtered" if c["source"] != "crop" else "alternative") if b != c else (
            "recovered" if b["source"] == "crop" else "unchanged")
        row = dict(frame=f["frame"], rgb_ns=f["rgb_ns"], track_id=a["track_id"], height=h,
                   size="lt64" if h < 64 else "64_127" if h < 128 else "ge128",
                   overlaps=int(i in overlaps), crop_status=entry.get("reason", "not_needed"),
                   inference_ms=entry.get("inference_ms", 0.), decision=decision)
        for g in "ABC":
            row[g] = groups[g][i]["valid_joints"]
            row[g+"_near_duplicate"] = int(i in flags[g])
        yield row


def compare(report):
    for name in ("all", "lt64", "64_127", "ge128", "overlap", "inferred"):
        rows = [r for r in report if name == "all" or name == r["size"]
                or (name == "overlap" and r["overlaps"]) or (name == "inferred" and r["inference_ms"] > 0)]
        if not rows:
            continue
        missing = sum(r["A"] < 6 for r in rows)
        for g in "ABC":
            ok = sum(r[g] >= 6 for r in rows)
            gain = sum(r["A"] < 6 <= r[g] for r in rows)
            if ok != len(rows)-missing+gain:
                raise ValueError("A valid pose was removed")
            yield dict(subset=name, group=g, track_rows=len(rows), adequate=ok,
                       coverage_pct=100*ok/len(rows), missing_before=missing, recovered=gain,
                       recovery_pct=100*gain/missing if missing else None,
                       near_duplicate_rows=sum(r[g+"_near_duplicate"] for r in rows),
                       flagged_recoveries=sum(r[g+"_near_duplicate"] for r in rows if r["A"] < 6 <= r[g]),
                       frames_with_pose=len({r["frame"] for r in rows if r[g] >= 6}))


def replay(root, folder, limit, verify=False):
    _, _, frames, cfg = inputs(root, limit)
    if cfg != read(folder/"cache_config.json"):
        raise ValueError("Cache differs from visual baseline")
    runtime = read(folder/"runtime.json")
    if (runtime["provider"] != "CUDAExecutionProvider" or
            cfg["baseline_code_and_models"][runtime["weights"]] != runtime["sha256"]):
        raise ValueError("Wrong RTMO model or backend")
    if verify:
        previous = read(folder/"summary.json")
        for file, digest in previous["sha256"].items():
            if checksum(folder/file) != digest:
                raise ValueError("Modified output " + file)
    report = []
    canvas = np.broadcast_to(np.uint8(0), (360, 640, 3))
    cache_hashes = {}
    with ExitStack() as stack:
        handles = {}
        for g in "BC":
            path = folder/f"poses_{g}.jsonl"
            handles[g] = stack.enter_context(path.open(encoding="utf8") if verify else
                                              path.with_suffix(".tmp").open("w", encoding="utf8"))
        for first in range(0, len(frames), BLOCK):
            cache = path_for(folder, first)
            cache_hashes[cache.name] = checksum(cache)
            for f, raw in zip(frames[first:first+BLOCK], read(cache), strict=True):
                if f["frame"] != raw["frame"]:
                    raise ValueError("Crop time mismatch")
                groups = recover(f["tracks"], raw["candidates"], canvas)
                for g, handle in handles.items():
                    record = dict(f, tracks=groups[g])
                    if verify:
                        if json.loads(next(handle)) != record:
                            raise ValueError(f"Replay mismatch at {f['frame']}, group {g}")
                    else:
                        handle.write(json.dumps(record, allow_nan=False, separators=(",", ":"))+"\n")
                report.extend(audit(f, groups, raw["candidates"]))
        if verify and any(next(handle, None) is not None for handle in handles.values()):
            raise ValueError("Extra frames")
    if not report:
        raise ValueError("Empty experiment. Use more frames.")
    rows = list(compare(report))
    if not limit:
        stats = read(root/"processed/semantic2d_visual_v1/audit.json")["stats"]
        if rows[0]["track_rows"] != stats["track_rows"] or rows[0]["adequate"] != stats["with_6_joints"]:
            raise ValueError("Unexpected A baseline")
    timings = [r["inference_ms"] for r in report if r["inference_ms"] > 0]
    summary = dict(frames=len(frames), sequence=cfg["source"]["sequence"], calls=len(timings),
                   crop_ms_median=float(np.median(timings)) if timings else None,
                   crop_seconds_total=sum(timings)/1000, groups=rows[:3],
                   decisions=dict(Counter(r["decision"] for r in report)),
                   crop_status=dict(Counter(r["crop_status"] for r in report)),
                   recovery_sha256=checksum(Path(__file__).with_name("mot_crop_ablation.py")),
                   code_sha256=checksum(Path(__file__)), scope="coverage and geometric diagnostics only")
    if verify:
        if (any(previous[k] != v for k, v in summary.items()) or read(folder/"comparison.json") != rows
                or read(folder/"cache_hashes.json") != cache_hashes):
            raise ValueError("Cannot reproduce summary or cache")
        print("PASS: full replay, paired outputs, source clocks, boxes, masks, IDs and counts")
    else:
        for g in "BC":
            (folder/f"poses_{g}.tmp").replace(folder/f"poses_{g}.jsonl")
        export(folder/"frame_audit.csv", report)
        export(folder/"comparison.csv", rows)
        write_json(folder/"comparison.json", rows)
        write_json(folder/"cache_hashes.json", cache_hashes)
        files = ["frame_audit.csv", "comparison.csv", "comparison.json", "poses_B.jsonl",
                 "poses_C.jsonl", "cache_config.json", "runtime.json", "cache_hashes.json"]
        write_json(folder/"summary.json", dict(summary, sha256={f:checksum(folder/f) for f in files}))
    for r in rows[:3]:
        print(f"{r['group']} {r['adequate']}/{r['track_rows']} ({r['coverage_pct']:.2f}%) "
              f"recovered={r['recovered']} flagged_recoveries={r['flagged_recoveries']}")
    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    for option in ("status", "verify", "analyze-only"):
        mode.add_argument("--"+option, action="store_true")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("Negative limit")
    dest = args.output or args.root / "results/semantic2d_crop_ablation_v1"
    if args.limit:
        dest = dest / f"smoke_{args.limit}"
    if args.status:
        for name in ("summary.json", "progress.json"):
            if (dest/name).exists():
                v = read(dest/name)
                print(dest, v.get("groups", v))
                break
        else:
            print("No checkpoint yet")
    elif args.verify:
        replay(args.root, dest, args.limit, True)
    else:
        with lock(dest):
            if not args.analyze_only:
                collect(args.root, dest, args.limit)
            replay(args.root, dest, args.limit)
