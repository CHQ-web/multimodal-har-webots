"""Render short diagnostic clips at the source timestamps, without new inference."""
import argparse
from collections import defaultdict, deque
import csv
from fractions import Fraction
import json
from pathlib import Path

import av
import cv2
import numpy as np

from extract_semantic2d import decode, index, read
from real_data import BASE, checksum, write_json
from tracking_video import BG, MINT, MUTED, ROSE, WHITE, Compositor, text


class Painter(Compositor):
    def __init__(self, fps):
        self.trails = defaultdict(lambda: deque(maxlen=fps))

    def draw(self, image, record, title):
        canvas = np.full((840, 1280, 3), BG, dtype=np.uint8)
        view = canvas[60:780]
        cv2.resize(image, (1280, 720), dst=view, interpolation=cv2.INTER_CUBIC)
        tracks = record["tracks"]
        self.overlay(view, tracks, (640, 360), record["frame"])
        valid = sum(t["valid_joints"] >= 6 for t in tracks)
        text(canvas, "Semantic2D", 22, 40, 28, MINT)
        text(canvas, title, 202, 40, 24, WHITE)
        text(canvas, "RF-DETR Nano   /   ByteTrack   /   RTMO-s", 1256, 39, 21, MUTED, right=True)
        stamp = round(record["timestamp_s"]*1000)
        clock = f"{stamp//60000:02d}:{stamp//1000%60:02d}.{stamp%1000:03d}"
        text(canvas, f"Frame {record['frame']:05}    {clock}", 22, 819, 23, WHITE, "mono")
        text(canvas, f"{len(tracks)} tracks", 455, 819, 22, WHITE)
        text(canvas, f"{valid} with 6+ joints", 660, 819, 22, MINT)
        text(canvas, f"{len(tracks)-valid} with fewer than 6", 1256, 819, 22, ROSE, right=True)
        return canvas


def clips(data):
    # Non-overlapping eight-second source windows. Deliberately include failures.
    stamps = np.array([r["timestamp_s"] for r in data])
    if stamps[-1] < 24:
        return [("Opening", 0, len(data))]
    counts = np.array([[sum(t["valid_joints"] >= 6 for t in r["tracks"]), len(r["tracks"])]
                       for r in data])
    bounds = np.searchsorted(stamps, np.arange(0, stamps[-1], 8.))
    candidates = list(zip(bounds[1:-1], bounds[2:]))
    good = max(candidates, key=lambda ab: counts[slice(*ab), 0].mean())
    candidates.remove(good)
    low = max(candidates, key=lambda ab: np.diff(counts[slice(*ab)], axis=1).mean())
    return [("Opening", 0, bounds[1]), ("Most poses per frame", *good),
            ("Most incomplete tracks per frame", *low)]


def render(root, src, dest):
    archive, meta, rows, fps = index(root, check_images=False)
    summary = read(src/"summary.json")
    if checksum(src/"poses.jsonl") != summary["sha256"]["poses.jsonl"] or read(src/"config.json")["source"] != meta:
        raise ValueError("Preview inputs changed")
    with (src/"poses.jsonl").open(encoding="utf8") as f:
        data = [json.loads(line) for line in f]
    if len(data) != summary["done"]:
        raise ValueError("Missing frames")
    dest.mkdir(exist_ok=True, parents=True)
    tmp = dest / "preview.tmp.mp4"
    video = dest / "preview.mp4"
    timeline, shots = [], []
    base = 0
    with archive.open("rb") as stream, av.open(str(tmp), "w", options={"movflags": "+faststart"}) as mux:
        codec = mux.add_stream("libx264", rate=fps)
        codec.width, codec.height, codec.pix_fmt = 1280, 840, "yuv420p"
        codec.codec_context.time_base = codec.time_base = Fraction(1, 1000000)
        codec.options = {"preset": "veryfast", "crf": "18", "bf": "0"}
        codec.thread_count = 4
        for title, a, b in clips(data):
            painter = Painter(fps)
            best = None
            for i in range(a, b):
                r = data[i]
                if r["frame"] != i or int(rows[i]["rgb_ns"]) != r["rgb_ns"]:
                    raise ValueError("Wrong RGB frame")
                canvas = painter.draw(decode(stream, rows[i]), r, title)
                v = av.VideoFrame.from_ndarray(canvas, format="bgr24")
                v.time_base = Fraction(1, 1000000)
                v.pts = base + round((r["rgb_ns"] - data[a]["rgb_ns"])/1000)
                timeline.append((v.pts, i, r["rgb_ns"], title))
                for packet in codec.encode(v):
                    mux.mux(packet)
                score = (sum(t["valid_joints"] >= 6 for t in r["tracks"]),
                         sum(t["valid_joints"] for t in r["tracks"]), -abs(i-(a+b)//2))
                if best is None or score > best[0]:
                    best = score, canvas
            shots.append(best[1])
            base = timeline[-1][0] + round(1e6/fps)
            print(title, a, b-1)
        for packet in codec.encode():
            mux.mux(packet)
    with av.open(str(tmp)) as src_video:
        for v, row in zip(src_video.decode(video=0), timeline, strict=True):
            if abs(float(v.pts*v.time_base)*1e6 - row[0]) > 1:
                raise ValueError("Unexpected presentation timestamp")
    tmp.replace(video)
    if not cv2.imwrite(str(dest/"example.jpg"), shots[min(1, len(shots)-1)], [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError("Preview snapshot failed")
    with (dest/"timeline.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["pts_us", "frame", "rgb_ns", "clip"])
        writer.writerows(timeline)
    write_json(dest/"preview.json", dict(frames=len(timeline), video_sha256=checksum(video),
               pose_sha256=summary["sha256"]["poses.jsonl"], source=meta["sequence"]))
    print("Verified all preview frames", video)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--limit", type=int, default=0, help="Use a completed smoke_N run")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = args.root / "processed/semantic2d_visual_v1"
    out = args.output or args.root / "results/semantic2d_visual_v1"
    if args.limit:
        folder = folder / f"smoke_{args.limit}"
        out = out / f"smoke_{args.limit}"
    render(args.root, folder, out)
