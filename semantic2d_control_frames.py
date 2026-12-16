"""Extract only the requested original RGB messages with the ROS interpreter."""
import csv
import json
from pathlib import Path
import sys

from rosbags.highlevel import AnyReader

from real_data import checksum, write_json


def extract(bag, sensors, labels, pairs, dest):
    topic = json.loads(sensors.read_text(encoding="utf8"))["rgb_topic"]
    with labels.open(encoding="utf8") as fp:
        wanted = {int(r["frame"]) for r in csv.DictReader(fp)}
    with pairs.open(encoding="utf8") as fp:
        rows = list(csv.DictReader(fp))
    dest.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with AnyReader([bag]) as reader:
        channels = [c for c in reader.connections if c.topic == topic]
        if not channels:
            raise ValueError("Missing RGB stream")
        for i, (c, arrival, raw) in enumerate(reader.messages(connections=channels)):
            if i not in wanted:
                continue
            msg = reader.deserialize(raw, c.msgtype)
            ts = msg.header.stamp
            if (int(rows[i]["rgb_index"]) != i or int(rows[i]["arrival_ns"]) != arrival
                    or int(rows[i]["rgb_ns"]) != ts.sec * 10**9 + ts.nanosec):
                raise ValueError(f"Unexpected RGB timing at {i}")
            path = dest / f"{i}.jpg"
            path.write_bytes(msg.data.tobytes())
            hashes[path.name] = checksum(path)
            if len(hashes) == len(wanted):
                break
    if len(hashes) != len(wanted):
        raise ValueError("Missing RGB frames")
    write_json(dest / "hashes.json", hashes)


if __name__ == "__main__":
    extract(*map(Path, sys.argv[1:]))
