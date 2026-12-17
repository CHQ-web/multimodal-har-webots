"""Audit the RGB training clips without opening held-out video data."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from extract_mot import lock
from real_data import BASE, checksum, safe_child, table, write_json

DATA = BASE/"datasets/DarkAct"
OUT = BASE/"processed/darkact_visual_v1"
LABELS = {"walk":"Walking", "stand":"Standing", "sit":"Sitting"}


def catalog():
    spec = {}
    ids = {}
    hashes = {}
    for split, count in [("train",1358),("test",586)]:
        ann = DATA/f"ARIM_v1/annotations/_rgb_{split}_annotations.txt"
        inventory = DATA/f"rgb_{split}.csv"
        for file in (ann,inventory):
            hashes[file.name] = checksum(file)
        expected = {}
        for line in ann.read_text(encoding="utf8").splitlines():
            file, number = line.split()
            action = file.split("/")[1]
            if action in LABELS:
                name = "ARIM_v1/videos/"+file
                if (not file.startswith("RGB/") or name in expected or
                        ids.setdefault(action,number)!=number):
                    raise ValueError("Ambiguous annotation: "+file)
                expected[name] = LABELS[action]
        with inventory.open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        if (len(rows)!=count or len(expected)!=count or
                any(r["split"]!=split for r in rows) or
                {r["path"]:r["label"] for r in rows}!=expected):
            raise ValueError("Split or label mismatch: "+split)
        spec[split] = rows
    stems = [Path(r["path"]).stem for rows in spec.values() for r in rows]
    if len(stems)!=len(set(stems)) or len(set(ids.values()))!=3:
        raise ValueError("Duplicate clip or inconsistent classes")
    return spec["train"], hashes


def inspect(row):
    path = safe_child(DATA,row["path"])
    item = dict(clip=path.stem,label=row["label"],path=row["path"],sha256="",
                fps=0,frames=0,width=0,height=0,frames25=0,windows=0,
                mean_gray=0,very_dark_frames=0,black_frames=0,issue="")
    try:
        item["sha256"] = checksum(path)
        cap = cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or fps not in (25,30) or fps!=float(row["fps"]):
                raise ValueError("open_or_fps")
            item["fps"]=fps
            means = []
            while True:
                ok,im = cap.read()
                if not ok:
                    break
                pts = cap.get(cv2.CAP_PROP_POS_MSEC)
                if not np.isfinite(pts) or abs(pts-len(means)*1000/fps)>.5:
                    raise ValueError("timestamp")
                h,w = im.shape[:2]
                if means and (h,w)!=(item["height"],item["width"]):
                    raise ValueError("resolution_change")
                item.update(width=w,height=h)
                means.append(cv2.mean(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))[0])
            n=len(means)
            if n!=count or n!=int(row["frames"]) or not n:
                raise ValueError("decode_count")
            # Same 40 ms clock as prepare_safer_windows.frames25, through the final PTS.
            ticks = (n-1)*25//int(fps)+1
            item.update(frames=n,frames25=ticks,windows=max(0,1+(ticks-32)//8),
                        mean_gray=round(float(np.mean(means)),3),very_dark_frames=sum(m<1 for m in means),
                        black_frames=sum(m==0 for m in means))
            if ticks<32 or item["black_frames"]==n:
                raise ValueError("too_short_or_black")
        finally:
            cap.release()
    except (OSError,ValueError,cv2.error) as error:
        item["issue"]=str(error)
    return item


def audit():
    rows,hashes = catalog()
    seen = {}
    report = []
    with ThreadPoolExecutor(4) as workers:
        for r in workers.map(inspect,rows):
            if not r["issue"]:
                first = seen.setdefault(r["sha256"],r)
                if first is not r:
                    r["issue"]="duplicate"
                    if first["label"]!=r["label"]:
                        first["issue"]=r["issue"]="conflicting_labels"
            report.append(r)
            if len(report)%100==0:
                print("Checked",len(report),"/",len(rows),flush=True)
    passed = [r for r in report if not r["issue"]]
    table(OUT/"quality.csv",report,list(report[0]))
    meta = dict(split="train",test_videos_opened=0,inputs=hashes,total=len(rows),
                passed=len(passed),excluded=dict(Counter(r["issue"] for r in report if r["issue"])),
                by_class=dict(Counter(r["label"] for r in passed)),
                frames25=sum(r["frames25"] for r in passed),candidate_windows=sum(r["windows"] for r in passed),
                quality_sha256=checksum(OUT/"quality.csv"),checker=checksum(Path(__file__)))
    write_json(OUT/"quality.json",meta)
    print(json.dumps(meta,indent=2))
    if not passed:
        raise SystemExit("No eligible videos")


if __name__=="__main__":
    with lock(OUT):
        audit()
