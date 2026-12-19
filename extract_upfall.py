"""Resume native-frame UP-Fall training and validation extraction. No test mode."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import time

from extract_mot import Models, lock
from real_data import checksum, table, write_json
from upfall_pose import OUT, FILES, DEST, REV, INDEX, SPLITS, read, inventory, extract


def write_retry(func,*args):
    for attempt in range(6):
        try:
            return func(*args)
        except PermissionError:
            if attempt==5:
                raise
            time.sleep(.2)


def check_result(folder,row):
    result = read(folder/"summary.json")
    if (result["clip"]!=row["clip"] or result["source"]!=row["relative_dir"]
            or result["split"]!=row["split"] or result["label"]!=row["label"]
            or result["first_frame"]!=0 or result["frames"]!=int(row["expected_frames"])
            or any(checksum(folder/name)!=result["sha256"][name] for name in FILES)):
        raise ValueError("Output differs from receipt: "+str(folder))
    return result


def run():
    rows = inventory()
    code = ("extract_upfall.py","upfall_pose.py","extract_mot.py","prepare_safer_windows.py",
            "association_variants.py","challenge_visual.py","webots_pose_association.py",
            "recover_occluded_pose.py")
    cfg = dict(revision=REV,index=checksum(INDEX),test_used=False,
               inputs={s:checksum(DEST/f"{s}_inventory.csv") for s in SPLITS},
               scripts={name:checksum(Path(__file__).with_name(name)) for name in code},
               sampling="Each source JPEG once. Time estimates use nominal 60 s duration.",
               detector="RF-DETR Nano CUDA",conf=.1,tracker="ByteTrack",high=.5,activation=.6,
               pose="RTMO-s CUDA",pose_threshold=.7,joint_threshold=.3,match_iou=.15,crop=False)
    if (OUT/"config.json").exists() and read(OUT/"config.json")!=cfg:
        raise ValueError("Configuration changed. Keep this run separate.")
    write_json(OUT/"config.json",cfg)
    total = sum(int(row["expected_frames"]) for row in rows)
    completed = []
    done = fresh = good = 0
    models = start = None
    progress = OUT/"progress.json"

    def notify(offset=0,valid=0,state="running"):
        now = time.monotonic()
        fps = (fresh+offset)/max(.001,now-start) if start else 0
        remaining = total-done-offset
        report = dict(state=state,updated=datetime.now().isoformat(timespec="seconds"),
                      pid=os.getpid(),completed_sequences=len(completed),total_sequences=len(rows),
                      frames=done+offset,total_frames=total,percent=round(100*(done+offset)/total,3),
                      split=row["split"],clip=row["clip"],current_frame=offset,
                      current_total=int(row["expected_frames"]),frames_with_6_joints=good+valid,
                      fps=round(fps,2),eta_hours=round(remaining/fps/3600,2) if fps else None)
        write_retry(write_json,progress,report)
        if offset or state=="completed":
            print(report["updated"],report["split"],report["clip"],
                  f"{offset}/{row['expected_frames']}",f"{done+offset}/{total}",
                  f"{fps:.2f} fps", "eta_h",report["eta_hours"],flush=True)

    for row in rows:
        dst = OUT/row["split"]/row["clip"]
        if (dst/"summary.json").is_file():
            result = check_result(dst,row)
        else:
            notify()
            if models is None:
                models = Models()
                write_json(OUT/"runtime.json",models.pose.info)
                start = time.monotonic()
            result = extract(row,dst,models,notify)
            fresh+=result["frames"]
            check_result(dst,row)
        done+=result["frames"]
        stats=result["stats"]
        good+=stats["with_6_joints_frames"]
        record = {k:row[k] for k in ("split","clip","subject","label","trial","camera")}
        record.update(frames=result["frames"],**stats)
        completed.append(record)
        print(f"{len(completed)}/{len(rows)} {row['clip']} pose6={stats['with_6_joints_frames']}/{result['frames']}",flush=True)
        write_retry(table,OUT/"coverage.csv",completed,list(record))
    if done!=total:
        raise ValueError("Frame count mismatch")
    notify(state="completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status",action="store_true")
    args = parser.parse_args()
    progress = OUT/"progress.json"
    if args.status:
        print(progress.read_text(encoding="utf8") if progress.exists() else "No progress yet")
        return
    with lock(OUT):
        try:
            run()
        except BaseException:
            if progress.exists():
                previous = read(progress)
                if previous["pid"]==os.getpid():
                    write_retry(write_json,progress,dict(previous,state="interrupted"))
            raise


if __name__=="__main__":
    main()
