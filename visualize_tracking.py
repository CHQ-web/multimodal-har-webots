"""Build local MOT / SAFER tracking videos from indexed images and original video timestamps."""
import argparse
import json
from pathlib import Path
from contextlib import closing

import av
import cv2
import numpy as np

from extract_mot import SEQUENCES, decode, inspect_inputs, lock
from real_data import BASE, CLASSES, LAB, checksum, safe_child, write_json


PILOT = "497ada303735dea1b07ab3659ab74b60e8ffddc5bdabf230e48c70fef228ca6c"
# Fixed development manifest indices, not test subjects. Each pair is a video and
# the first interval to use. Changes require consecutive, touching annotations.
EXAMPLES = (
    ("Walking", ((24, 12), (34, 26), (26, 52))),
    ("Standing", ((32, 17), (16, 9), (3, 15))),
    ("Sitting", ((20, 17), (10, 0), (4, 0))),
    ("Transition", ((11, 9), (5, 10), (7, 8))),
)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def safer_jobs(root):
    manifest = root / "manifests/safer_pilot.json"
    if checksum(manifest) != PILOT:
        raise ValueError("SAFER pilot changed. Review the example indices before selecting clips.")
    videos = read(manifest)["videos"]
    for group, examples in EXAMPLES:
        for number, (video_index, interval) in enumerate(examples, 1):
            v = videos[video_index]
            if v["split"] not in ("train", "validation") or not v["video"].startswith(LAB+"Videos/"):
                raise ValueError("Expected SAFER development input")
            change = group == "Transition"
            spans = v["intervals"][interval:interval + (2 if change else 1)]
            start = (spans[0][0] + 39)//40
            stop = spans[-1][1]//40
            if change:
                if spans[0][1] != spans[1][0] or spans[0][2] == spans[1][2]:
                    raise ValueError("Expected two adjacent action labels")
                start = max(start, min(stop-250, (spans[1][0]+39)//40-125))
            else:
                if CLASSES[spans[0][2]] != group:
                    raise ValueError("Incorrect activity selection")
                start += max(0, (stop-start-250)//2)
            stop = min(start+250, stop)
            yield dict(name=f"SAFER_{group}_{number:02}", dataset="safer", fps=25,
                       frames=stop-start, start=start, split=v["split"], video_index=video_index,
                       spans=spans, source=v["video"], size=v["bytes"], camera=v["camera"])


def safer_frames(root, job):
    path = safe_child(root/"datasets/SAFER_Activities", job["source"])
    if path.stat().st_size != job["size"]:
        raise ValueError("Source size changed")
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        if stream.average_rate != 25:
            raise ValueError("This pilot requires 25 Hz source video")
        origin = stream.start_time or 0
        first = job["start"]
        src.seek(origin + int(first / (25 * stream.time_base)), stream=stream, backward=True)
        current = first
        for fr in src.decode(stream):
            position = (fr.pts - origin) * stream.time_base * 25
            if position < first:
                continue
            if position != current:
                raise ValueError(f"Discontinuous source video clock: {position} vs {current}")
            label = next(CLASSES[c] for a,b,c in job["spans"] if a <= current*40 < b)
            yield current, label, fr.to_ndarray(format="bgr24")
            current += 1
            if current == first + job["frames"]:
                return
        raise EOFError("SAFER source ended early")


def prepare_safer(root, folder, job, models):
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / (job["name"]+".json")
    if final.exists():
        old = read(final)
        if old["job"] != job or len(old["data"]) != job["frames"]:
            raise ValueError(f"Unexpected SAFER cache: {final}")
        return final
    if not models:
        from prepare_safer_windows import CudaPose
        pose = CudaPose()
        from challenge_visual import setup_detector
        models.extend((pose, setup_detector()))
    from prepare_safer_windows import extract_frame, prefetch
    from association_variants import make_tracker
    pose, detector = models
    tracker = make_tracker(25)
    data = []
    print("Extract", job["name"], job["frames"], flush=True)
    with closing(safer_frames(root, job)) as stream, closing(prefetch(stream)) as frames:
        for i, label, bgr in frames:
            image = cv2.resize(bgr, (1280, 720))
            tracks = []
            for det in extract_frame(image, detector, tracker, pose, None):
                r = det["recovered"]
                mask = (np.asarray(r["scores"]) >= .3).astype(int)
                tracks.append(dict(track_id=det["raw_track_id"], box=det["box"],
                                   keypoints=r["keypoints"], scores=r["scores"],
                                   source=det["source"], valid_joints=int(mask.sum()), mask=mask.tolist()))
            data.append(dict(frame=i, label=label, tracks=tracks))
            if len(data) % 50 == 0:
                print(f"  {len(data)}/{job['frames']}", flush=True)
    if len(data) != job["frames"]:
        raise ValueError("Frame count mismatch")
    write_json(final, dict(job=job, data=data, coordinate_size=[1280,720], provider=pose.info))
    return final


def safer_render_frames(root, job, cache):
    data = read(cache)
    with closing(safer_frames(root, job)) as frames:
        for (i, label, bgr), row in zip(frames, data["data"], strict=True):
            if i != row["frame"] or label != row["label"]:
                raise ValueError("Mismatched frame metadata")
            yield bgr, row, data["coordinate_size"]


def mot_frames(root, job, poses):
    archive, _, rows, fps = inspect_inputs(root, job["name"])
    with archive.open("rb") as src, poses.open(encoding="utf8") as f:
        for idx, line in zip(rows, f, strict=True):
            row = json.loads(line)
            if row["frame"] != int(idx["frame"]) or abs(row["frame"]/fps-row["timestamp_s"]) > 1e-6:
                raise ValueError("MOT timeline mismatch")
            bgr = decode(src, idx)
            yield bgr, row, (bgr.shape[1], bgr.shape[0])


def jobs(root, dataset):
    if dataset in ("all", "mot"):
        for seq in SEQUENCES:
            meta = read(root/"processed/mot_visual_v1"/seq/"summary.json")
            yield dict(name=seq, dataset="mot", fps=int(meta["fps"]), frames=meta["frames"], start=0)
    if dataset in ("all", "safer"):
        yield from safer_jobs(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset", choices=("all", "safer", "mot"), default="all")
    parser.add_argument("--clip", help="One name, e.g. MOT17-02 or SAFER_Walking_01")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true")
    action.add_argument("--prepare-only", action="store_true", help="Cache SAFER poses on GPU only")
    action.add_argument("--verify", action="store_true", help="Check hashes and decode every exported frame")
    action.add_argument("--gallery", action="store_true", help="Rebuild the local video index without inference")
    parser.add_argument("--redraw", action="store_true", help="Re-render videos from existing pose records")
    args = parser.parse_args()
    out = args.output or args.root/"results/tracking_visuals"
    cache = args.root/"processed/safer_visual_v1"
    selection = [j for j in jobs(args.root,args.dataset) if not args.clip or j["name"]==args.clip]
    if not selection:
        parser.error("No matching clip")
    print("Output", out, flush=True)
    if args.gallery:
        from tracking_gallery import gallery
        gallery(out)
        return
    if args.status:
        for j in selection:
            n = j["name"]
            ready = j["dataset"] == "mot" or (cache/(n+".json")).is_file()
            done = (out/(n+".mp4")).is_file() and (out/(n+".json")).is_file()
            print(f"{n:24} {j['frames']:4d} frames    "+("rendered" if done else "poses ready" if ready else "pending"))
        return
    if args.verify:
        from tracking_video import verify
        for job in selection:
            verify(out, job)
        return
    models = []
    with lock(cache if args.prepare_only else out):
        for job in selection:
            if job["dataset"] == "safer":
                path = cache/(job["name"]+".json")
                if not path.is_file() and not args.prepare_only:
                    with lock(cache):
                        path = prepare_safer(args.root, cache, job, models)
                else:
                    path = prepare_safer(args.root, cache, job, models)
                if args.prepare_only:
                    continue
                stream = safer_render_frames(args.root,job,path)
            else:
                if args.prepare_only:
                    continue
                path = args.root/"processed/mot_visual_v1"/job["name"]/"poses.jsonl"
                if checksum(path) != read(path.parent/"summary.json")["sha256"][path.name]:
                    raise ValueError("Modified MOT predictions")
                stream = mot_frames(args.root,job,path)
            from tracking_video import render
            with closing(stream):
                render(out, job, path, stream, args.redraw)
        if not args.prepare_only:
            from tracking_gallery import gallery
            gallery(out)


if __name__ == "__main__":
    main()
