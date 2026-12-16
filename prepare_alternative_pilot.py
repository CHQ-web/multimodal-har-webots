"""Index independent real development streams without modifying the frozen benchmark."""

import argparse
from bisect import bisect_right
import csv
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import zipfile

import numpy as np

from real_data import BASE, checksum, write_json


LOBBY = "2024-04-04-12-16-41"
CAMERA = "/zed_node/rgb_raw/image_raw_color/compressed"


def export(path, columns, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def tracking(root, out, seq):
    import duckdb
    source = root / "datasets/trackbench" / seq.split("-")[0].lower()
    target = out / seq
    target.mkdir()
    with duckdb.connect() as db:
        def records(name, columns, order):
            data = db.read_parquet(str(source / (name + ".parquet")))
            projection = ",".join(f'"{key}"' for key in columns.split(","))
            return data.filter(f"sequence = '{seq}'").project(projection).order(order).fetchall()

        [(fps, count, split)] = records("sequences", "fps,num_frames,source_split", "fps")
        frames = records("frames/index_full", "frame,member,offset,size", "frame")
        if split != "train" or [r[0] for r in frames] != list(range(count)):
            raise ValueError("Incomplete frame index or unexpected split")
        archive = source / "frames" / (seq + ".tar")
        with tarfile.open(archive, "r:") as tar:
            for _, name, offset, size in frames:
                info = tar.getmember(name)
                if (info.offset_data, info.size) != (offset, size):
                    raise ValueError("Image offsets differ from TrackBench index")
        export(target / "frames.csv", ["frame", "member", "offset", "size"], frames)
        fields = ["frame", "track_id", "x", "y", "w", "h", "visibility", "class_name", "ignore"]
        boxes = records("annotations/boxes", ",".join(fields), "frame,track_id")
        export(target / "gt_only.csv", fields, boxes)
        db.read_parquet(str(source / "annotations/boxes.parquet")).create_view("all_boxes")
        db.execute("""CREATE TEMP TABLE people AS
            SELECT frame, track_id AS id, x+w/2 AS cx, x, y, w, h, visibility
            FROM all_boxes WHERE sequence=? AND NOT "ignore" AND class_name='pedestrian'""", [seq])
        ids, targets = db.execute("SELECT count(distinct id),count(*) FROM people").fetchone()
        partial = db.execute("""
            WITH runs AS (SELECT id,frame,visibility,frame-row_number() OVER
              (PARTITION BY id ORDER BY frame) AS grp FROM people
              WHERE visibility>=0.2 AND visibility<0.8)
            SELECT id,min(frame),max(frame),round(avg(visibility),3) FROM runs
            GROUP BY id,grp HAVING count(*)>=5 ORDER BY min(frame),id""").fetchall()
        export(target / "partial_review.csv", ["id", "start", "end_inclusive", "mean_visibility"], partial)
        crossings = db.execute("""
            WITH box_pairs AS (
              SELECT a.frame AS f, a.id AS i, b.id AS j, a.cx-b.cx AS dx
              FROM people a JOIN people b ON a.frame=b.frame AND a.id<b.id
              WHERE a.x<b.x+b.w AND b.x<a.x+a.w AND a.y<b.y+b.h AND b.y<a.y+a.h),
            runs AS (SELECT *, f-row_number() OVER (PARTITION BY i,j ORDER BY f) AS grp FROM box_pairs)
            SELECT i,j,min(f),max(f) FROM runs GROUP BY i,j,grp
            HAVING count(*)>=3 AND min(dx)<0 AND max(dx)>0 ORDER BY min(f),i,j""").fetchall()
        export(target / "crossing_review.csv", ["id1", "id2", "start", "end_inclusive"], crossings)
    return dict(archive=str(archive.relative_to(root)), fps=fps, frames=count, target_ids=ids,
                target_boxes=targets, partial_candidates=len(partial), crossing_candidates=len(crossings))


def sensors(root, out):
    from rosbags.highlevel import AnyReader
    source = root / "datasets/TempleRAIL/semantic2d/rosbags" / (LOBBY + ".zip")
    target = out / "semantic2d"
    target.mkdir()
    bag = target / (LOBBY + ".bag")
    with zipfile.ZipFile(source) as archive, archive.open(bag.name) as stream, bag.open("xb") as dst:
        shutil.copyfileobj(stream, dst, length=1024 * 1024)
    frames, scans, ranges = [], [], []
    geometry = None
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic in ("/scan", CAMERA)]
        for conn, arrival, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if conn.topic == CAMERA:
                frames.append((stamp, arrival))
            else:
                g = [len(msg.ranges), msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max]
                if geometry is not None and geometry != g:
                    raise ValueError("Changing laser geometry")
                geometry = g
                scans.append((stamp, arrival))
                ranges.append(msg.ranges.copy())
    if not scans or not frames:
        raise ValueError("Missing RGB or laser")
    # Enforce both sensor-time causality and availability in recorded delivery order.
    selected, ages = [], []
    stamp_order = [s[0] for s in scans]
    if any(b < a for a, b in zip(stamp_order, stamp_order[1:])):
        raise ValueError("Scan header times out of order")
    stop = 0
    for frame, (stamp, arrival) in enumerate(frames):
        while stop < len(scans) and scans[stop][1] <= arrival:
            stop += 1
        i = bisect_right(stamp_order, stamp, hi=stop) - 1
        if i < 0 or stamp - stamp_order[i] > 50_000_000:
            selected.append((frame, stamp, arrival, -1, ""))
        else:
            age = (stamp - stamp_order[i]) / 1e6
            selected.append((frame, stamp, arrival, i, age))
            ages.append(age)
    export(target / "pairs.csv", ["rgb_index", "rgb_ns", "arrival_ns", "scan_index", "age_ms"], selected)
    raw = np.stack(ranges)
    valid = np.isfinite(raw) & (raw >= geometry[3]) & (raw <= geometry[4]) & (raw > 0)
    np.savez_compressed(target / "scans.npz", raw=raw, valid=valid,
                        stamp_ns=np.array(scans)[:, 0], arrival_ns=np.array(scans)[:, 1])
    return dict(sequence=LOBBY, rgb_topic=CAMERA, scan_topic="/scan", rgb_frames=len(frames),
                scans=len(scans), paired=len(ages), tolerance_ms=50, duration_s=(frames[-1][0]-frames[0][0])/1e9,
                median_age_ms=float(np.median(ages)) if ages else None, beams=geometry[0],
                angle_min=geometry[1], angle_increment=geometry[2], range_min=geometry[3],
                range_max=geometry[4], spatial_projection_verified=False, identity_and_action_gt_verified=False)


def prepare_dropout(output):
    """Keep original invalidity separate. Pack masks along the beam axis."""
    folder = output / "semantic2d"
    with np.load(folder / "scans.npz") as data:
        valid = data["valid"]
        stamps, arrivals = data["stamp_ns"], data["arrival_ns"]
    frames = np.loadtxt(folder / "pairs.csv", delimiter=",", skiprows=1,
                        usecols=(0, 1, 2, 3), dtype=np.int64)
    latest = np.minimum(np.searchsorted(stamps, frames[:, 1], side="right"),
                        np.searchsorted(arrivals, frames[:, 2], side="right")) - 1
    latest[frames[:, 1] - stamps[latest.clip(min=0)] > 50_000_000] = -1
    if not np.array_equal(latest, frames[:, 3]):
        raise ValueError("Failed independent causal pairing check")
    seed = 20261216
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, 100, size=valid.shape, dtype=np.uint8)
    masks = {f"drop_beam_{pct}": np.packbits(valid & (draws < pct), axis=1) for pct in (10, 30)}
    # Each 100-scan block has one randomly positioned gap of 3 complete scans.
    gap = np.zeros(len(valid), dtype=bool)
    for start in range(0, len(valid) - 99, 100):
        first = start + int(rng.integers(0, 98))
        gap[first:first+3] = True
    with (folder / "dropout_masks.npz").open("xb") as stream:
        np.savez_compressed(stream, seed=seed, beams=valid.shape[1], drop_scan_gap3=gap, **masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--masks-only", action="store_true", help="Add masks to a pilot built without them")
    args = parser.parse_args()
    root = args.root
    output = root / "processed/jrdb_alternative_pilot_v1"
    if args.masks_only:
        prepare_dropout(output)
        return
    if output.exists():
        raise FileExistsError(output)
    safer = root / "processed/safer_cuda/497ada303735dea1"
    details = json.loads((safer / "windows.json").read_text(encoding="utf8"))
    if details["test_used"] or set(details["splits"]) != {"train", "validation"}:
        raise ValueError("Unexpected SAFER split")
    for split, meta in details["splits"].items():
        if checksum(safer / (split + ".npz")) != meta["sha256"]:
            raise ValueError("SAFER hash mismatch")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        out = Path(tmp) / "pilot"
        out.mkdir()
        mot = {seq: tracking(root, out, seq) for seq in ("MOT17-02", "MOT17-11", "MOT20-01")}
        print(mot, flush=True)
        summary = dict(scope="Independent development streams only. No cross-dataset sensor pairing.",
                       safer_dir=str(safer.relative_to(root)), safer_splits=details["splits"],
                       tracking=mot, semantic2d=sensors(root, out))
        prepare_dropout(out)
        write_json(out / "manifest.json", summary)
        print(summary["semantic2d"])
        out.rename(output)
    print(output)


if __name__ == "__main__":
    main()
