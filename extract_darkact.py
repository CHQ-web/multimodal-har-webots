"""DarkAct RGB train-only, resumable by clip. Use --status while running."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import time

from darkact_quality import DATA, OUT, catalog
from extract_mot import Models, PRODUCTS, associate, lock
from real_data import checksum, safe_child, table, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def plan():
    meta = read(OUT/"quality.json")
    original, hashes = catalog()
    if (meta["inputs"]!=hashes or checksum(OUT/"quality.csv")!=meta["quality_sha256"]
            or meta["checker"]!=checksum(Path(__file__).with_name("darkact_quality.py"))):
        raise ValueError("Rerun darkact_quality.py before extraction")
    with (OUT/"quality.csv").open(encoding="utf-8-sig",newline="") as f:
        all_rows = list(csv.DictReader(f))
    if [(r["path"],r["label"]) for r in all_rows]!=[(r["path"],r["label"]) for r in original]:
        raise ValueError("Training manifest changed")
    rows = [r for r in all_rows if not r["issue"]]
    # Inspect a median-brightness example from each class first, then the full split.
    first = []
    for label in ("Walking","Standing","Sitting"):
        group = sorted((r for r in rows if r["label"]==label),key=lambda r:float(r["mean_gray"]))
        first.append(group[len(group)//2])
    return first+[r for r in rows if r not in first]


def extract(row,folder,models,notify):
    from prepare_safer_windows import frames25
    from association_variants import make_tracker
    video = safe_child(DATA,row["path"])
    folder.mkdir(parents=True,exist_ok=True)
    fps = 25
    tracker = make_tracker(fps)
    stats = Counter()
    length = int(row["frames25"])
    with ExitStack() as stack:
        files = [stack.enter_context((folder/(name+".part")).open("w",encoding="utf8",newline=""))
                 for name in PRODUCTS]
        det, trk = csv.writer(files[0]),csv.writer(files[1])
        det.writerow(["frame","confidence","x1","y1","x2","y2"])
        trk.writerow(["frame","track_id","x1","y1","x2","y2"])
        n = 0
        for i,ms,source,image in frames25(video):
            if i!=n or not 0<=ms-source+1e-4<40.001:
                raise ValueError("Frame gap or invalid timing: "+row["clip"])
            obs = models.predict(image)
            before = [stats[k] for k in ("track_rows","matched","with_6_joints")]
            associate(obs,tracker,i,fps,(det,trk,files[2]),stats)
            for key,old in zip(("track_rows","matched","with_6_joints"),before):
                stats[key+"_frames"] += int(stats[key]>old)
            n+=1
            if n%50==0:
                notify(row["clip"],n)
        if length!=n:
            raise ValueError("Changed sample count: "+row["clip"])
    for name in PRODUCTS:
        (folder/(name+".part")).replace(folder/name)
    result = dict(clip=row["clip"],label=row["label"],input_sha256=row["sha256"],
                  frames=n,fps=fps,stats=dict(stats),sha256={k:checksum(folder/k) for k in PRODUCTS})
    write_json(folder/"summary.json",result)
    return result


def run(limit):
    rows = plan()
    config = dict(quality=checksum(OUT/"quality.csv"),split="train",fps=25,enhancement=False,
                  detector="RF-DETR Nano",confidence=.1,tracker="ByteTrack",high=.5,activation=.6,
                  pose="RTMO-s CUDA",pose_score=.7,joint_score=.3,crop=False,
                  code={s:checksum(Path(__file__).with_name(s)) for s in
                        ("extract_darkact.py","extract_mot.py","prepare_safer_windows.py",
                         "association_variants.py","recover_occluded_pose.py","challenge_visual.py")})
    cfg = OUT/"config.json"
    if cfg.exists() and read(cfg)!=config:
        raise ValueError("Changed configuration or inputs. Use a separate output version.")
    write_json(cfg,config)
    total = sum(int(r["frames25"]) for r in rows)
    results = []
    start = time.monotonic()
    done = fresh = good = 0
    models = None

    def notify(clip="",offset=0,state="running"):
        rate = (fresh+offset)/max(1e-6,time.monotonic()-start)
        write_json(OUT/"progress.json",dict(state=state,updated=datetime.now().isoformat(timespec="seconds"),
                   pid=os.getpid(),completed_clips=len(results),total_clips=len(rows),
                   current_clip=clip,current_frame=offset,frames=done+offset,total_frames=total,
                   percent=round((done+offset)*100/total,2),completed_frames_with_6_joints=good,
                   fps=round(rate,2),eta_hours=round((total-done-offset)/rate/3600,2) if rate else None))

    notify()
    for row in rows:
        folder = OUT/"train"/row["clip"]
        receipt = folder/"summary.json"
        if checksum(safe_child(DATA,row["path"]))!=row["sha256"]:
            raise ValueError("Changed source: "+row["clip"])
        if receipt.exists():
            result = read(receipt)
            if (result["input_sha256"]!=row["sha256"] or result["frames"]!=int(row["frames25"])
                    or any(checksum(folder/k)!=result["sha256"][k] for k in PRODUCTS)):
                raise ValueError("Modified result: "+str(folder))
        else:
            notify(row["clip"])
            if models is None:
                models = Models()
                write_json(OUT/"runtime.json",models.pose.info)
            result = extract(row,folder,models,notify)
            fresh+=result["frames"]
        n = result["frames"]
        stats = result["stats"]
        done+=n
        good+=stats["with_6_joints_frames"]
        results.append(dict(clip=row["clip"],label=row["label"],frames=n,
                            mean_gray=row["mean_gray"],**stats))
        print(f"{len(results)}/{len(rows)} {row['clip']} frames={n} "
              f"tracked={stats['track_rows_frames']} pose6={stats['with_6_joints_frames']}",flush=True)
        if len(results)%10==0:
            table(OUT/"coverage.csv",results,list(results[0]))
        notify()
        if limit and len(results)>=limit:
            break
    table(OUT/"coverage.csv",results,list(results[0]))
    notify(state="completed" if done==total else "pilot")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--status",action="store_true")
    p.add_argument("--pilot",action="store_true",help="First full clip of each class, reused on resume")
    args = p.parse_args()
    if args.status:
        for name in ("quality.json","runtime.json","progress.json"):
            if (OUT/name).exists():
                d=read(OUT/name)
                print(name,{k:v for k,v in d.items() if k not in ("inputs","checker","quality_sha256")})
        return
    with lock(OUT):
        if args.pilot and (OUT/"progress.json").exists() and read(OUT/"progress.json")["completed_clips"]>3:
            raise SystemExit("Already beyond pilot. Use --status or resume without --pilot.")
        try:
            run(3 if args.pilot else None)
        except BaseException:
            progress=OUT/"progress.json"
            if progress.exists() and read(progress)["state"]=="running":
                write_json(progress,dict(read(progress),state="interrupted"))
            raise


if __name__=="__main__":
    main()
