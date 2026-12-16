"""Full ROS-timed A/B/C replay plus short and exhaustive slow-motion reviews."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

import av
import cv2
import numpy as np

from extract_semantic2d import BASE, checksum, decode, index, lock, read, write_json
from tracking_video import BG, GOLD, MINT, MUTED, PANEL, ROSE, WHITE, text
from visualize_mot_abc import Replay, decision, focus_path


US = Fraction(1, 1_000_000)
KINDS = ("highlights", "review", "full")
FIELDS = ("pts_us", "rgb_index", "rgb_ns", "source_us", "segment", "target_id", "focus_id",
          "focus_decision", "tracks", "A", "B", "C", "joints_A", "joints_B", "joints_C", "changed_ids")


def load(root):
    archive, meta, frames, fps = index(root)
    src = root / "processed/semantic2d_visual_v1"
    crops = root / "results/semantic2d_crop_ablation_v1"
    result = read(crops/"summary.json")
    cfg = read(crops/"cache_config.json")
    if meta != cfg["source"] or result["frames"] != len(frames):
        raise ValueError("The crop results and RGB archive do not match")
    paths = [src/"poses.jsonl", crops/"poses_B.jsonl", crops/"poses_C.jsonl"]
    hashes = [cfg["baseline"]["poses.jsonl"]] + [result["sha256"][p.name] for p in paths[1:]]
    if hashes != [checksum(p) for p in paths]:
        raise ValueError("Pose files changed")
    data = []
    stats = Counter()
    for g, path in zip("ABC", paths):
        with path.open(encoding="utf8") as fp:
            for i, (line, row) in enumerate(zip(fp, frames, strict=True)):
                f = json.loads(line)
                if f["frame"] != i or any(f[k] != int(row[k]) for k in ("rgb_ns", "scan_index", "arrival_ns")):
                    raise ValueError(f"Different frame clocks at {g}/{i}")
                tracks = {t["track_id"]:t for t in f["tracks"]}
                if len(tracks) != len(f["tracks"]):
                    raise ValueError("Repeated ID")
                if g == "A":
                    data.append([])
                    stats["track_rows"] += len(tracks)
                else:
                    a = data[i][0]
                    if tracks.keys() != a.keys() or any(t["box"] != a[k]["box"] for k, t in tracks.items()):
                        raise ValueError("A/B/C boxes or IDs differ")
                data[i].append(tracks)
                stats[g] += sum(t["valid_joints"] >= 6 for t in tracks.values())
    for r in result["groups"]:
        if stats[r["group"]] != r["adequate"] or stats["track_rows"] != r["track_rows"]:
            raise ValueError("Source count mismatch")
    changes = {(i,k):decision(group,k) for i,group in enumerate(data) for k in group[0]
               if group[1][k] != group[2][k]}
    audit = crops/"frame_audit.csv"
    if checksum(audit) != result["sha256"][audit.name]:
        raise ValueError("Changed event list")
    with audit.open(encoding="utf8") as fp:
        expected = {(int(r["frame"]),int(r["track_id"])):r["decision"] for r in csv.DictReader(fp)
                    if r["decision"] in {"filtered","alternative"}}
    if changes != expected:
        raise ValueError("Unmatched B/C differences")
    origin = int(frames[0]["rgb_ns"])
    stamps = np.array([(int(r["rgb_ns"])-origin+500)//1000 for r in frames])
    info = dict(name="Semantic2D   /   Lobby", frames=len(frames), fps=fps, stats=dict(stats),
                archive=meta, pose_hashes=hashes, renderer=checksum(Path(__file__)),
                drawing=[checksum(Path(__file__).with_name(n)) for n in ("visualize_mot_abc.py", "tracking_video.py")])
    return archive, frames, data, changes, stamps, info


def segments(kind, stamps, changes):
    # Intervals are inclusive source indices. Each review segment follows a single ID.
    if kind == "full":
        return [(0, len(stamps)-1, None, "Full sequence")]
    if kind == "highlights":
        spans = [(2035,2035,40,"Small box"), (5078,5078,166,"Crop rejected"),
                 (5082,5082,168,"Alternative pose")]
        pad = 1_600_000
    else:
        spans = []
        by_id = defaultdict(list)
        for i, tid in sorted(changes):
            by_id[tid].append(i)
        for tid, seq in by_id.items():
            start = last = seq[0]
            for i in seq[1:]:
                if stamps[i]-stamps[last] > 1_400_000:
                    spans.append((start,last,tid,"Review"))
                    start = i
                last = i
            spans.append((start,last,tid,"Review"))
        spans.sort()
        pad = 700_000
    return [(int(np.searchsorted(stamps,stamps[a]-pad)),
             int(np.searchsorted(stamps,stamps[b]+pad,side="right"))-1,tid,title)
            for a,b,tid,title in spans]


def plan(kind, stamps, data, changes, fps):
    parts = segments(kind, stamps, changes)
    auto = focus_path(data, fps) if kind == "full" else None
    start = 0
    timeline = []
    for segment, (a,b,target,title) in enumerate(parts,1):
        for i in range(a,b+1):
            focus = auto[i] if auto is not None else target if target in data[i][0] else None
            pts = start + int(stamps[i]-stamps[a]) * (1 if auto is not None else 2)
            timeline.append((pts,i,segment,target,focus,title))
        start = timeline[-1][0] + round(2e6/fps)
    if kind == "review":
        shown = Counter((i,k) for _,i,_,_,k,_ in timeline if (i,k) in changes)
        if shown != Counter(changes.keys()):
            raise ValueError("The review must show every changed frame and ID exactly once")
    return timeline


def csv_row(step, group, source, stamp):
    pts, i, segment, target, focus, _ = step
    counts = [sum(t["valid_joints"] >= 6 for t in g.values()) for g in group]
    diff = " ".join(str(k) for k in sorted(group[0]) if group[1][k] != group[2][k])
    joints = [g[focus]["valid_joints"] for g in group] if focus is not None else [""]*3
    state = decision(group, focus) if focus is not None else "none"
    return [pts,i,source["rgb_ns"],stamp,segment,target,focus,state,len(group[0]),*counts,*joints,diff]


def decorate(canvas, step, sections, stamp, state, focus):
    _, i, segment, target, _, title = step
    canvas[1000:1054, 810:] = BG
    ms = (stamp+500)//1000
    label = f"RGB {i:05d}     {ms//60000:02d}:{ms//1000%60:02d}.{ms%1000:03d}"
    text(canvas,label,1894,1033,23,WHITE,"mono",True)
    if target is None:
        text(canvas,"Original timing",880,1033,21,MUTED)
    else:
        text(canvas,f"{title}   {segment}/{sections}    ID {target}    0.5x",845,1033,21,GOLD)
    if focus is None:
        canvas[567:999,24:1896] = PANEL
        msg = "No confirmed tracks" if target is None else f"ID {target} is absent in this frame"
        text(canvas,msg,680,794,34,MUTED)
    if state in ("filtered","alternative"):
        canvas[82:148,1288:1294] = ROSE if state == "filtered" else GOLD


def verify(folder, kind, source, timeline):
    _, frames, data, changes, stamps, info = source
    receipt = read(folder/f"{kind}.json")
    if receipt["input"] != info or receipt["frames"] != len(timeline):
        raise ValueError("Different video inputs")
    for name,h in receipt["outputs"].items():
        if checksum(folder/name) != h:
            raise ValueError("Changed output " + name)
    with av.open(str(folder/f"{kind}.mp4")) as src, (folder/f"{kind}.csv").open(encoding="utf8") as fp:
        stream = src.streams.video[0]
        stream.thread_type = "AUTO"
        if (stream.width,stream.height,stream.codec_context.name) != (1920,1080,"h264"):
            raise ValueError("Wrong format")
        rows = csv.reader(fp)
        if next(rows) != list(FIELDS):
            raise ValueError("Timeline fields changed")
        for frame, fields, step in zip(src.decode(stream), rows, timeline, strict=True):
            pts,i = step[:2]
            expected = csv_row(step,data[i],frames[i],stamps[i])
            if fields != ["" if v is None else str(v) for v in expected]:
                raise ValueError(f"{kind} incorrect frame metadata at {i}")
            if abs(frame.pts*frame.time_base/US - pts) > 1:
                raise ValueError(f"{kind} presentation timestamp mismatch at {i}")
    print("PASS", kind, len(timeline), "frames", flush=True)


def render(folder, kind, source, timeline, encoder, redraw):
    archive, frames, data, changes, stamps, info = source
    receipt = folder/f"{kind}.json"
    if not redraw and receipt.exists():
        old = read(receipt)
        if old["input"] == info and all((folder/k).is_file() and checksum(folder/k)==h
                                         for k,h in old["outputs"].items()):
            print("Already generated", kind, flush=True)
            return
    tmp = folder/f"{kind}.tmp.mp4"
    side = folder/f"{kind}.tmp.csv"
    progress = folder/f"{kind}.progress.json"
    previous = None
    changed = Counter()
    started = perf_counter()
    total = len(timeline)
    print(kind, total, encoder, flush=True)
    with archive.open("rb") as stream, side.open("w",newline="",encoding="utf8") as fp, av.open(
            str(tmp),"w",options={"movflags":"+faststart"}) as dst:
        writer = csv.writer(fp)
        writer.writerow(FIELDS)
        codec = dst.add_stream(encoder,rate=info["fps"])
        codec.width,codec.height,codec.pix_fmt = 1920,1080,"yuv420p"
        codec.codec_context.time_base = codec.time_base = US
        codec.options = ({"preset":"p4","rc":"constqp","qp":"19","bf":"0","g":"15"}
                         if encoder=="h264_nvenc" else {"preset":"veryfast","crf":"18","bf":"0","g":"15"})
        for n,step in enumerate(timeline,1):
            pts,i,segment,target,focus,_ = step
            if previous != segment:
                painter = Replay(info)
                previous = segment
            canvas, _, state = painter.draw(i,decode(stream,frames[i]),data[i],focus)
            decorate(canvas,step,timeline[-1][2],stamps[i],state,focus)
            if (i,focus) in changes:
                changed[state] += 1
            if kind=="highlights" and (i,focus) in {(2035,40),(5078,166),(5082,168)}:
                if not cv2.imwrite(str(folder/f"rgb_{i}.png"),canvas):
                    raise ValueError("Failed preview")
            writer.writerow(csv_row(step,data[i],frames[i],stamps[i]))
            video = av.VideoFrame.from_ndarray(canvas,format="bgr24")
            video.time_base,video.pts = US,pts
            for pkt in codec.encode(video):
                dst.mux(pkt)
            if n==1 or n%500==0 or n==total:
                elapsed = perf_counter()-started
                write_json(progress,dict(done=n,total=total,elapsed_s=elapsed))
                print(kind,n,total,round(elapsed,1),"s",flush=True)
        for pkt in codec.encode():
            dst.mux(pkt)
    video, sheet = folder/f"{kind}.mp4", folder/f"{kind}.csv"
    with av.open(str(tmp)) as check:
        if check.streams.video[0].frames != total:
            raise ValueError("Incomplete MP4")
        duration = check.duration/av.time_base
    tmp.replace(video)
    side.replace(sheet)
    files = [video,sheet]
    if kind=="highlights":
        files.extend(folder/f"rgb_{i}.png" for i in (2035,5078,5082))
    write_json(receipt,dict(input=info,encoder=encoder,frames=total,segments=timeline[-1][2],
                            duration_s=duration,focus_changes=dict(changed),
                            outputs={f.name:checksum(f) for f in files}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=BASE)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--kind",choices=KINDS,nargs="+",default=KINDS)
    parser.add_argument("--encoder",choices=("h264_nvenc","libx264"),default="h264_nvenc")
    mode = parser.add_mutually_exclusive_group()
    for option in ("verify","redraw","status"):
        mode.add_argument("--"+option,action="store_true")
    args = parser.parse_args()
    folder = args.output or args.root/"results/semantic2d_abc_videos"
    print(folder,flush=True)
    if args.status:
        for k in args.kind:
            p = folder/f"{k}.progress.json"
            print(k,read(p) if p.exists() else "pending", "MP4 saved" if (folder/f"{k}.json").exists() else "")
        return
    cv2.setNumThreads(1)
    source = load(args.root)
    _, _, data, changes, stamps, info = source
    for kind in args.kind:
        timeline = plan(kind,stamps,data,changes,info["fps"])
        if args.verify:
            verify(folder,kind,source,timeline)
        else:
            with lock(folder):
                render(folder,kind,source,timeline,args.encoder,args.redraw)


if __name__ == "__main__":
    main()
