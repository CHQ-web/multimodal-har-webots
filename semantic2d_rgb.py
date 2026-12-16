"""Index the original ROS JPEG bytes for sequential and random-access replay."""
import argparse
import csv
import json
from pathlib import Path

from rosbags.highlevel import AnyReader

from real_data import BASE, checksum, write_json


def prepare(root):
    pilot = root / "processed/jrdb_alternative_pilot_v1"
    spec = json.loads((pilot / "manifest.json").read_text(encoding="utf8"))["semantic2d"]
    bag = pilot / "semantic2d" / (spec["sequence"] + ".bag")
    summary = json.loads((root / "results/semantic2d_calibration_v1/summary.json").read_text(encoding="utf8"))
    if checksum(bag) != summary["source_hashes"][bag.name]:
        raise ValueError("Unexpected source bag")
    pairs = root / "results/semantic2d_calibration_v1/pairs_scan_end.csv"
    with pairs.open(encoding="utf8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    out = root / "processed/semantic2d_rgb_v1"
    out.mkdir(exist_ok=True)
    count = 0
    with AnyReader([bag]) as reader, (out / "images.tmp").open("wb") as data, (
            out / "index.tmp").open("w", newline="", encoding="utf8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["frame", "rgb_ns", "arrival_ns", "scan_index", "offset", "size", "member"])
        connections = [c for c in reader.connections if c.topic == spec["rgb_topic"]]
        for i, (c, arrival, raw) in enumerate(reader.messages(connections=connections)):
            msg = reader.deserialize(raw, c.msgtype)
            ts = msg.header.stamp
            stamp = ts.sec * 10**9 + ts.nanosec
            row = rows[i]
            if [i, stamp, arrival] != [int(row[k]) for k in ("rgb_index", "rgb_ns", "arrival_ns")]:
                raise ValueError(f"RGB timing differs at frame {i}")
            jpeg = msg.data.tobytes()
            if not jpeg.startswith(b"\xff\xd8"):
                raise ValueError(f"Expected JPEG at frame {i}")
            writer.writerow([i, stamp, arrival, row["scan_index"], data.tell(), len(jpeg), f"{i:06d}.jpg"])
            data.write(jpeg)
            count += 1
    if count != spec["rgb_frames"] or count != len(rows):
        raise ValueError("Incomplete frames")
    archive, index = out / "images.bin", out / "frames.csv"
    (out / "images.tmp").replace(archive)
    (out / "index.tmp").replace(index)
    write_json(out / "manifest.json", dict(sequence=spec["sequence"], frames=count,
               bag_sha256=summary["source_hashes"][bag.name], pairs_sha256=checksum(pairs),
               index_sha256=checksum(index), archive_sha256=checksum(archive)))
    print(f"Indexed {count} original JPEG frames in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    prepare(parser.parse_args().root)
