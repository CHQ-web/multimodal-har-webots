"""Pack verified, tracked development observations for the UP-Fall identity audit."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
from real_data import checksum, write_json
from extract_mot import lock
from upfall_pose import OUT, DEST, SPLITS, REV, read

HERE = Path(__file__).resolve().parent
CACHE = HERE/"results/upfall_qa_inputs"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def pack(row):
    clip,split = row["clip"],row["split"]
    src = OUT/split/clip
    meta = read(src/"summary.json")
    n = int(row["expected_frames"])
    check(meta["source"]==row["relative_dir"] and meta["label"]==row["label"]
          and meta["split"]==split and meta["frames"]==n and meta["first_frame"]==0
          and (meta["width"],meta["height"])==(224,224),clip)
    for name in ("trajectories.csv","poses.jsonl"):
        check(checksum(src/name)==meta["sha256"][name],clip+" changed "+name)
    tracks,boxes,xy,scores,masks = [],[],[],[],[]
    with (src/"poses.jsonl").open(encoding="utf8") as f:
        for i,line in enumerate(f):
            obs=json.loads(line)
            check(obs["frame"]==i and abs(obs["timestamp_s"]-i/meta["fps_estimate"])<1e-6,clip)
            ids=set()
            for item in obs["tracks"]:
                t=item["track_id"]
                check(isinstance(t,int) and t>=0 and t not in ids and
                      sum(item["mask"])==item["valid_joints"],clip)
                ids.add(t)
                tracks.append((i,t))
                boxes.append(item["box"])
                xy.append(item["keypoints"])
                scores.append(item["scores"])
                masks.append(item["mask"])
    check(i+1==n and len(tracks)==meta["stats"]["track_rows"],clip)
    ft=np.asarray(tracks,dtype=np.int32).reshape(-1,2)
    b=np.asarray(boxes,np.float32).reshape(-1,4)
    k=np.asarray(xy,np.float32).reshape(-1,17,2)
    s=np.asarray(scores,np.float32).reshape(-1,17)
    m=np.asarray(masks)
    check(len(ft)==len(b)==len(k)==len(s) and np.isfinite(b).all() and np.isfinite(k).all()
          and np.isfinite(s).all() and (b[:,2:]>b[:,:2]).all() and (s>=0).all()
          and (s<=1).all() and np.array_equal(m.reshape(-1,17),s>=.3),clip+" invalid pose")
    tr=np.loadtxt(src/"trajectories.csv",delimiter=",",skiprows=1,ndmin=2)
    check(len(tr)==len(ft) and (not len(tr) or (np.array_equal(ft,tr[:,:2]) and
          np.allclose(b,tr[:,2:],atol=1e-4,rtol=0))),clip+" track mismatch")
    target=CACHE/(clip+".npz")
    np.savez(target,ft=ft,box=b,xy=k,scores=s)
    return dict(**row,sha=checksum(target),input_sha=meta["sha256"]["poses.jsonl"],
                expected_good=meta["stats"]["with_6_joints_frames"])


def main():
    progress=read(OUT/"progress.json")
    config=read(OUT/"config.json")
    check(progress["state"]=="completed" and config["revision"]==REV and config["test_used"] is False,"source")
    rows=[]
    for split,(subjects,count,frames) in SPLITS.items():
        file=DEST/f"{split}_inventory.csv"
        check(checksum(file)==config["inputs"][split],"inventory changed")
        with file.open(encoding="utf-8-sig",newline="") as f:
            batch=list(csv.DictReader(f))
        check(len(batch)==count and sum(int(r["expected_frames"]) for r in batch)==frames,split)
        for r in batch:
            check(r["split"]==split and r["subject"] in {f"Subject{i}" for i in subjects},split)
            r["clip"]=r["relative_dir"].replace("/","_")
            check(r["clip"].replace("_","").isalnum(),"path")
            rows.append(r)
    check(len({r["clip"] for r in rows})==len(rows),"duplicate sequence")
    with lock(CACHE),ThreadPoolExecutor(3) as pool:
        items=[]
        for entry in pool.map(pack,rows):
            items.append(entry)
            if len(items)%25==0:
                print(len(items),flush=True)
        write_json(CACHE/"inputs.json",dict(root=str(CACHE),items=items,source=checksum(OUT/"config.json"),
                                           packer=checksum(Path(__file__))))
        print("Verified",len(items))


if __name__=="__main__":
    main()
