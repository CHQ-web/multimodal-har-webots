"""Optional local visual spot checks and independent replays of zero-window videos."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from safer_quality import BASE, CLASSES, STRIDE, audit, require, write_json


def recheck_empty(report, scenes, out):
    if not report["no_windows"]:
        return
    from prepare_safer_windows import (CudaPose, extract_frame, prepared_frames,
                                       sample_times, stable_windows)
    pose = CudaPose()
    from challenge_visual import setup_detector
    from association_variants import make_tracker
    detector = setup_detector()
    details = []
    for item in report["no_windows"]:
        video = scenes[item["scene"]]
        spans = video["intervals"]
        records, rejected = {}, Counter()
        last = -2
        for i, _, source, image in prepared_frames(video["path"], sample_times(spans)):
            if last+1 != i:
                tracker = make_tracker(25)
            records[i] = source, extract_frame(image, detector, tracker, pose, None)
            last = i
        replay = list(stable_windows(records, spans, STRIDE[video["split"]], rejected))
        row = dict(item, sampled_frames=len(records), replay_windows=len(replay),
                   frames_with_tracks=sum(bool(tracks) for _, tracks in records.values()),
                   replay_rejections=dict(rejected))
        print(row, flush=True)
        details.append(row)
    write_json(out/"empty_replay.json", details)


def sample(video, times):
    import av
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        start = stream.start_time or 0
        src.seek(start + int(max(0,times[0]-200)/1000/stream.time_base), stream=stream)
        last, i = None, 0
        for frame in src.decode(stream):
            t = float((frame.pts-start)*stream.time_base*1000)
            while t > times[i]+1e-4:
                require(last is not None and -.0001 <= times[i]-last[0] < 80.001,
                        f"Bad sample time in {video.name} at {times[i]} ms")
                yield last[0], last[1].to_ndarray(format="bgr24")
                i += 1
                if i == len(times):
                    return
            last = t, frame


def preview(data, scenes, report, out):
    panels, log = [], []
    for split, d in data.items():
        for c, label in enumerate(CLASSES):
            idx = np.flatnonzero(d["y"] == c)
            j = int(idx[len(idx)//2])
            panels.append((d["scene"][j], j, label, int(d["end"][j]-31)*40))
    for split, d in data.items():
        j = int(np.abs(d["X"][..., :2]).max(axis=(1,2,3)).argmax())
        panels.append((d["scene"][j], j, "Check XY", int(d["end"][j]-31)*40))
    for item in report["no_windows"]:
        v = scenes[item["scene"]]
        panels.append((item["scene"], None, "No windows", (min(v["schedule"])-31)*40))
    tiles = []
    for scene, j, title, start in panels:
        v = scenes[scene]
        times = [start, start+600, start+1240]
        frames = list(sample(v["path"], times))
        require(len(frames) == 3, "Missing preview")
        row = np.hstack([cv2.resize(image, (384,216), interpolation=cv2.INTER_AREA) for _,image in frames])
        bar = np.full((32, row.shape[1], 3), (39,30,22), np.uint8)
        label = f"{title}    {v['split']}    window {j}    {start/1000:.2f} s"
        cv2.putText(bar, label, (10, 23), 0, .59, (238,248,250), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar,row]))
        log.append(dict(scene=str(scene), index=j, title=title, times_ms=times,
                        decoded_ms=[t for t,_ in frames]))
    for name, tile in (("actions", tiles[:6]), ("review", tiles[6:])):
        require(cv2.imwrite(str(out/f"{name}.jpg"), np.vstack(tile)), "Preview write failed")
    write_json(out/"preview.json", log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--recheck-empty", action="store_true")
    args = p.parse_args()
    result, arrays, sources, _ = audit(args.root)
    dest = args.root/"results/safer_quality_v1"/result["manifest_sha256"][:16]
    dest.mkdir(exist_ok=True, parents=True)
    preview(arrays, sources, result, dest)
    print("Preview", dest, flush=True)
    if args.recheck_empty:
        recheck_empty(result, sources, dest)
