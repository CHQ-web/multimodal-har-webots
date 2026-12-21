"""Re-extract contiguous 25 Hz tracks across annotated SAFER validation changes."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import time
import sys
import numpy as np

from real_data import BASE, TAGS, CLASSES, checksum, safe_child, time_ms, verify, write_json
from safer_quality import read, require
from train_fusion_j_seeds import EVALUATION
from replay_ost_safer import engine, HERE, OST, REV

BRIDGES = {"sitting_down":2,"getting_up":None}


def load_spans(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader = csv.reader(f)
        header = [n.strip().lower().replace("_"," ") for n in next(reader)]
        a,b,c = [header.index(n) for n in ("action","start time","end time")]
        rows = [(time_ms(r[b]),time_ms(r[c]),r[a].strip().casefold()) for r in reader
                if len(r)>max(a,b,c) and r[b].strip() and r[c].strip()]
    require(all(s<e for s,e,_ in rows),"Bad annotation")
    return sorted(rows)


def changes(rows):
    for i,(s,e,label) in enumerate(rows):
        if label not in TAGS or not i:
            continue
        new = TAGS[label]
        j,bridge = i-1,"direct"
        if rows[j][2] in BRIDGES:
            bridge = rows[j][2]
            j -= 1
        if j<0 or rows[j][2] not in TAGS:
            continue
        a,b,source = rows[j]
        old = TAGS[source]
        if old==new or any(rows[t][1]!=rows[t+1][0] for t in range(j,i)):
            continue
        if (bridge=="sitting_down" and new!=2) or (bridge=="getting_up" and old!=2):
            continue
        if any(stop>a for _,stop,_ in rows[:j]) or (i+1<len(rows) and rows[i+1][0]<e):
            continue
        if b-a<400 or s-a<1280 or e-s<1280:
            continue
        yield dict(old=old,new=new,old_start=a,old_stop=b,start=s,stop=e,bridge=bridge,
                   boundary=(s+39)//40)


def plan():
    src = read(EVALUATION/"snapshot/config.json")["I"]
    manifest = Path(src["manifest"])
    require(checksum(manifest)==src["windows"],"Wrong cohort")
    sources = manifest.with_name("sources.json")
    require(checksum(sources)==read(manifest)["files"]["sources.json"],"Changed sources")
    cfg = read(sources)
    pilot = BASE/"manifests/safer_pilot.json"
    require(checksum(pilot)==cfg["safer_pilot"] and not cfg["test_used"],"Wrong pilot")
    folder = BASE/"datasets/SAFER_Activities"
    catalog = {r["rfilename"]:r for r in read(BASE/"manifests/safer_public_metadata.json")["siblings"]}
    eligible = []
    for v in read(pilot)["videos"]:
        if v["split"]!="validation":
            continue
        scene = "safer_validation_"+Path(v["video"]).stem
        orig = cfg["safer"][scene]
        require(orig["split"]=="validation" and orig["subject"]==v["subject"],"Wrong validation source")
        path = safe_child(folder,v["annotation"])
        verify(path,catalog[v["annotation"]])
        events = list(changes(load_spans(path)))
        if events:
            eligible.append(dict(scene=scene,subject=v["subject"],video=str(safe_child(folder,v["video"])),
                         sha=orig["sha256"],annotation=str(path),annotation_sha=checksum(path),events=events))
    return dict(scenes=eligible,manifest=str(manifest),windows=src["windows"],classes=list(CLASSES),
                split="validation",test_used=False,engine=REV,driver=checksum(Path(__file__)),
                pipeline={k:checksum(HERE/k) for k in ("prepare_safer_windows.py","causal_occlusion_recovery.py",
                          "challenge_visual.py","association_variants.py")})


def worker(dst, plan_builder=plan):
    from prepare_safer_windows import CudaPose, prepared_frames, prefetch, extract_frame
    from association_variants import make_tracker
    from challenge_visual import setup_detector
    from causal_occlusion_recovery import normalize_pose
    cfg = read(dst/"plan.json")
    require(cfg==plan_builder(),"Plan changed")
    pose = CudaPose()
    detector = setup_detector()
    stats = {}
    start = time.perf_counter()
    for entry in cfg["scenes"]:
        path = Path(entry["video"])
        require(checksum(path)==entry["sha"],"Video checksum mismatch")
        times = sorted({(r["boundary"]+n)*40 for r in entry["events"] for n in range(-38,35)})
        rows = []
        last = -2
        for i,t,pts,image in prefetch(prepared_frames(path,times)):
            if i!=last+1:
                tracker = make_tracker(25)
            last = i
            people = extract_frame(image,detector,tracker,pose,None)
            person = people[0] if len(people)==1 else None
            box = np.asarray(person["box"] if person else [0]*4,dtype=np.float32)
            x = normalize_pose(box,person,"recovered") if person else np.zeros((17,4),dtype=np.float32)
            rows.append((i,pts,len(people),person["raw_track_id"] if person else -1,box,x))
            if len(rows)%100==0:
                write_json(dst/"progress.json",dict(scene=entry["scene"],frames=len(rows),
                     expected=len(times),completed=len(stats),elapsed=time.perf_counter()-start))
        require(rows and all(p<=i*40+1e-4 and i*40-p<80 for i,p,*_ in rows),"Timing issue")
        file = dst/(entry["scene"]+".npz")
        np.savez_compressed(file,**dict(zip(("tick","pts","count","tid","box","x"),map(np.asarray,zip(*rows)))))
        stats[file.name] = dict(sha=checksum(file),frames=len(rows),expected=len(times))
        write_json(dst/"completed.json",stats)
    write_json(dst/"receipt.json",dict(plan=checksum(dst/"plan.json"),files=stats,rtmo=pose.info,
               test_used=False,elapsed=time.perf_counter()-start))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        cfg = plan()
        dst = BASE/"results/transitions_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        dst.mkdir(parents=True)
        write_json(dst/"plan.json",cfg)
        print("Output",dst,"events",sum(len(s["events"]) for s in cfg["scenes"]),flush=True)
        engine(OST.resolve())
        from open_scientisttwo.runner import execute
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker",str(dst)],HERE,timeout=14400)
        print("Completed",dst)
