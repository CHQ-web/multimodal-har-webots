"""UP-Fall RGB extraction at native frame indices. Never resample untimed JPG files."""
import csv
import hashlib
import json
import time
from collections import Counter
from contextlib import ExitStack

import cv2
import numpy as np

from extract_mot import PRODUCTS, associate
from fetch_upfall_v2 import ROOT, REPO, INDEX, DEST, REV
from real_data import checksum, safe_child, write_json

OUT = ROOT/"processed/upfall_visual_v1"
FILES = PRODUCTS + ("raw_poses.jsonl",)
LABELS = {"Walking":"Activity6", "Standing":"Activity7", "Sitting":"Activity8"}
SPLITS = {"train":(range(1,13),201,214162), "val":(range(13,16),50,53182)}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inventory():
    progress = read(DEST/"progress.json")
    if progress["state"]!="completed" or progress["revision"]!=REV:
        raise ValueError("Require complete pinned UP-Fall inventory")
    records = {}
    for split,(subjects,count,total) in SPLITS.items():
        with (DEST/f"{split}_inventory.csv").open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows)!=count or sum(int(r["expected_frames"]) for r in rows)!=total:
            raise ValueError("Unexpected inventory totals")
        for r in rows:
            s,action,t,c = r["subject"],LABELS[r["label"]],r["trial"],r["camera"]
            folder = f"{s}/{action}/{t}/{c}"
            if (r["split"]!=split or s not in {f"Subject{i}" for i in subjects}
                    or t not in ("Trial1","Trial2","Trial3") or c not in ("Camera1","Camera2")
                    or folder!=r["relative_dir"] or folder in records):
                raise ValueError("Split or path mismatch")
            source = safe_child(REPO,folder)
            with (source.parent/"metadata.csv").open(encoding="utf-8-sig",newline="") as f:
                meta, = [i for i in csv.DictReader(f) if i["camera_id"]==c[6:]]
            if (meta["split"],meta["subject_id"],meta["activity_id"],meta["activity_name"],
                    meta["trial_id"],meta["frame_count"]) != (
                    split,s[7:],action[8:],r["label"].lower(),t[5:],r["expected_frames"]):
                raise ValueError("Metadata mismatch: "+folder)
            records[folder] = dict(**r,clip=folder.replace("/","_"),hashes={})
    with INDEX.open(encoding="ascii") as f:
        for path,sha,size in csv.reader(f,delimiter="\t"):
            folder,name = path.rsplit("/",1)
            if folder in records:
                frames = records[folder]["hashes"]
                if name in frames:
                    raise ValueError(path)
                frames[name] = (sha,int(size))
    for r in records.values():
        n = int(r["expected_frames"])
        if sorted(r["hashes"])!=[f"frame_{i:04d}.jpg" for i in range(1,n+1)]:
            raise ValueError("Non-contiguous index: "+r["clip"])
    return list(records.values())


def image_at(row,index):
    name = f"frame_{index+1:04d}.jpg"
    path = REPO/row["relative_dir"]/name
    sha,size = row["hashes"][name]
    data = path.read_bytes()
    if len(data)!=size or hashlib.sha256(data).hexdigest()!=sha:
        raise ValueError("Corrupt JPEG: "+str(path))
    image = cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Decode error: "+str(path))
    return image


def extract(row,dst,models,notify,*,pilot=False):
    from association_variants import make_tracker
    dst.mkdir(parents=True,exist_ok=True)
    n = int(row["expected_frames"])
    # Activities 6–8 are nominally 60 s. This estimate is for tracker aging
    # and approximate display times only, never ground-truth synchronization.
    fps = n/60.
    tracker = make_tracker(round(fps))
    length = 96 if pilot else n
    start = (n-length)//2 if pilot else 0
    stats = Counter()
    begin = time.monotonic()
    with ExitStack() as stack:
        files = [stack.enter_context((dst/(k+".part")).open("w",encoding="utf8",newline="")) for k in FILES]
        det,trk = csv.writer(files[0]),csv.writer(files[1])
        det.writerow(["frame","confidence","x1","y1","x2","y2"])
        trk.writerow(["frame","track_id","x1","y1","x2","y2"])
        for j in range(length):
            i = start+j
            image = image_at(row,i)
            if j==0:
                height,width = image.shape[:2]
            if image.shape[:2]!=(height,width):
                raise ValueError("Frame size changed")
            obs = models.predict(image)
            files[3].write(json.dumps(dict(frame=i,keypoints=obs["keypoints"].tolist(),
                        scores=obs["scores"].tolist()),separators=(",",":"),allow_nan=False)+"\n")
            measures = ("detections","track_rows","raw_poses","matched","with_6_joints")
            old = [stats[k] for k in measures]
            associate(obs,tracker,i,fps,(det,trk,files[2]),stats)
            for k,v in zip(measures,old):
                stats[k+"_frames"]+=int(stats[k]>v)
            stats["multi_track_frames"]+=int(stats["track_rows"]-old[1]>1)
            if (j+1)%50==0:
                notify(j+1,stats["with_6_joints_frames"])
    for k in FILES:
        (dst/(k+".part")).replace(dst/k)
    result = dict(clip=row["clip"],label=row["label"],split=row["split"],frames=length,
                  source=row["relative_dir"],first_frame=start,jpeg_number_offset=1,
                  width=width,height=height,fps_estimate=fps,tracker_fps=round(fps),
                  timestamp_note="Estimated from nominal 60 s. Not measured PTS.",
                  stats=dict(stats),elapsed_seconds=round(time.monotonic()-begin,3),
                  sha256={k:checksum(dst/k) for k in FILES})
    write_json(dst/"summary.json",result)
    return result


def pilot_run():
    from extract_mot import Models,lock
    from real_data import table
    with lock(OUT):
        chosen = [r for r in inventory() if r["subject"]=="Subject1" and r["trial"]=="Trial1"]
        if len(chosen)!=6:
            raise ValueError("Missing pilot inputs")
        models = Models()
        results = []
        for r in chosen:
            result = extract(r,OUT/"pilot"/r["clip"],models,lambda *args: None,pilot=True)
            record = dict(clip=r["clip"],label=r["label"],frames=result["frames"],
                          seconds=result["elapsed_seconds"],**result["stats"])
            results.append(record)
            table(OUT/"pilot"/"coverage.csv",results,list(record))
            print(record,flush=True)


if __name__=="__main__":
    pilot_run()
