"""Check MOT frame order, identities, output hashes and COCO-17 masks without loading GT."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from extract_mot import PRODUCTS, SEQUENCES, inspect_inputs
from real_data import BASE, checksum


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(root, out, seq, limit):
    _, _, index, fps = inspect_inputs(root, seq)
    n = min(len(index), limit or len(index))
    dst = out / seq
    meta = json.loads((dst / "summary.json").read_text(encoding="utf8"))
    require(meta["sequence"] == seq and meta["frames"] == n and meta["fps"] == fps, "Timing mismatch")
    for name in PRODUCTS:
        require(checksum(dst / name) == meta["sha256"][name], f"Modified {name}")
    require(len(list((dst / "observations").glob("*.npz"))) == n, "Incomplete observations")
    with (dst / "detections.csv").open(encoding="utf8", newline="") as stream:
        det = 0
        for row in csv.DictReader(stream):
            require(0 <= int(row["frame"]) < n and 0 <= float(row["confidence"]) <= 1, "Invalid detection")
            det += 1
    total = matched = six = count = 0
    with (dst / "trajectories.csv").open(encoding="utf8", newline="") as tracks, \
            (dst / "poses.jsonl").open(encoding="utf8") as poses:
        reader = csv.DictReader(tracks)
        for i, line in enumerate(poses):
            frame = json.loads(line)
            require(frame["frame"] == i and abs(frame["timestamp_s"] - i/fps) < 1e-6, "Frame clock mismatch")
            count += 1
            seen = set()
            for person in frame["tracks"]:
                tid = person["track_id"]
                require(tid >= 0 and tid not in seen, f"Duplicate or invalid track at frame {i}")
                seen.add(tid)
                tr = next(reader, None)
                require(tr and int(tr["frame"]) == i and int(tr["track_id"]) == tid, "Track ID mismatch")
                require([float(tr[k]) for k in ("x1", "y1", "x2", "y2")] == person["box"], "Box mismatch")
                kp, scores = np.asarray(person["keypoints"]), np.asarray(person["scores"])
                require(kp.shape == (17, 2) and scores.shape == (17,), "Unexpected pose shape")
                require(np.isfinite(kp).all() and np.isfinite(scores).all(), "Non-finite values")
                mask = np.asarray(scores, dtype=np.float32) >= .3
                require(mask.tolist() == person["mask"] and int(mask.sum()) == person["valid_joints"],
                        "Inconsistent joint mask")
                require(person["source"] in ("full", "missing"), "Unknown pose source")
                require(person["source"] == "full" or not mask.any(), "Missing pose marked valid")
                total += 1
                matched += int(person["source"] == "full")
                six += int(person["valid_joints"] >= 6)
        require(next(reader, None) is None and count == n, "Inconsistent row count")
    stats = meta["stats"]
    require([stats[k] for k in ("detections", "track_rows", "matched", "with_6_joints")]
            == [det, total, matched, six], "Summary mismatch")
    print(f"PASS {seq} frames={n} detections={det} track_rows={total} matched={matched} "
          f"with_6_joints={six} coverage={six/max(total, 1):.1%}")
    return np.array([n, det, total, matched, six])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sequences", nargs="+", choices=SEQUENCES, default=SEQUENCES)
    args = parser.parse_args()
    dest = args.output or args.root / "processed/mot_visual_v1"
    if args.limit:
        dest = dest / f"smoke_{args.limit}"
    totals = sum(check(args.root, dest, name, args.limit) for name in args.sequences)
    print("TOTAL frames, detections, track rows, matched, with >=6 joints:", totals.tolist())
