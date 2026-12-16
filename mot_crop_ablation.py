"""Paired development evaluation of full-frame poses, crop recovery and spatial safeguards."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from extract_mot import SEQUENCES, inspect_inputs, lock
from mot_crop_cache import collect, filename, inputs, read
from real_data import BASE, checksum, write_json
from webots_pose_association import skeleton_box


def export(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def recover(tracks, candidates, canvas):
    """Replay identical ROI predictions using the project's original geometric checks."""
    from recover_occluded_pose import crop_candidate
    groups = {g:list(tracks) for g in "ABC"}
    boxes = [np.asarray(p["box"],float) for p in tracks]
    used = [skeleton_box(np.array(p["keypoints"]),np.array(p["scores"])) for p in tracks
            if p["valid_joints"]>=6]
    missing = [i for i,p in enumerate(tracks) if p["valid_joints"]<6]
    if [tracks[i]["track_id"] for i in missing] != [r["id"] for r in candidates]:
        raise ValueError("Crop/track key mismatch")
    rows = dict(zip(missing,candidates))
    for i in sorted(missing,key=lambda i:-np.prod(boxes[i][2:]-boxes[i][:2])):
        entry = rows[i]

        def replay(roi):
            if list(roi.shape) != entry["shape"]:
                raise ValueError("Changed ROI")
            return entry["keypoints"],entry["scores"]

        others = [b for j,b in enumerate(boxes) if j!=i]
        for group in "BC":
            match, reason = crop_candidate(replay,canvas,boxes[i],others if group=="C" else [],
                                           used if group=="C" else [])
            if group=="B" and reason!=entry["reason"]:
                raise ValueError("Crop replay changed")
            if match is None:
                continue
            k,s = match
            mask = s>=.3
            groups[group][i] = dict(tracks[i], source="crop", keypoints=k.tolist(),scores=s.tolist(),
                                    mask=mask.astype(int).tolist(),valid_joints=int(mask.sum()))
            if group=="C":
                used.append(skeleton_box(k,s))
    return groups


def iou_matrix(boxes, targets):
    a = np.asarray(boxes,dtype=float).reshape(-1,1,4)
    b = np.asarray(targets,dtype=float).reshape(1,-1,4)
    overlap = np.prod(np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])),axis=2)
    area = lambda arr: np.maximum(0,arr[...,2:]-arr[...,:2]).prod(axis=2)
    return overlap / np.maximum(area(a)+area(b)-overlap,1e-8)


def labels(root,name):
    by_frame = defaultdict(list)
    path = root/"processed/jrdb_alternative_pilot_v1"/name/"gt_only.csv"
    with path.open(newline="",encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["class_name"]!="pedestrian" or row["ignore"].lower()!="false":
                continue
            x,y,w,h = [float(row[k]) for k in ("x","y","w","h")]
            by_frame[int(row["frame"])].append((int(row["track_id"]),[x,y,x+w,y+h],float(row["visibility"])))
    return by_frame,checksum(path)


def audit(frame, groups, truth, candidates):
    # GT is read only here, after A/B/C are fixed. These are proxies, not joint ground truth.
    targets = [b for _,b,_ in truth]
    overlaps = iou_matrix([p["box"] for p in groups["A"]],targets)
    rr,cc = linear_sum_assignment(np.where(overlaps>=.5,1-overlaps,1e5))
    gt_index = {i:j for i,j in zip(rr,cc) if overlaps[i,j]>=.5}
    cache = {row["id"]:row for row in candidates}
    for i,p in enumerate(groups["A"]):
        j = gt_index.get(i)
        entry = cache.get(p["track_id"],{})
        height = p["box"][3]-p["box"][1]
        item = dict(frame=frame,track_id=p["track_id"],height=height,
                    gt_id=truth[j][0] if j is not None else -1,
                    visibility=truth[j][2] if j is not None else "",
                    crop_status=entry.get("reason","not_needed"),ms=entry.get("inference_ms",0.))
        for g,persons in groups.items():
            t=persons[i]
            item[g]=t["valid_joints"]
            item[g+"_risk"]=""
            if j is not None and t["valid_joints"]>=6:
                sk=skeleton_box(np.asarray(t["keypoints"]),np.asarray(t["scores"]))
                sim=iou_matrix([sk],targets)[0]
                item[g+"_risk"]=int(sim.max()>sim[j]+.10)
        yield item


def stats(name, rows, subset):
    total=len(rows)
    missing=sum(r["A"]<6 for r in rows)
    for g in "ABC":
        adequate=sum(r[g]>=6 for r in rows)
        recovered=sum(r["A"]<6<=r[g] for r in rows)
        if adequate!=total-missing+recovered:
            raise ValueError("Full-frame poses were lost")
        assessed=[r[g+"_risk"] for r in rows if r[g+"_risk"]!=""]
        yield dict(sequence=name,subset=subset,group=g,track_rows=total,adequate=adequate,
                   coverage_pct=round(100*adequate/total,3) if total else None,
                   recovered=recovered,missing_before=missing,
                   recovery_pct=round(100*recovered/missing,3) if missing else None,
                   mean_joints=round(sum(r[g] for r in rows)/total,3) if total else None,
                   gt_assessed=len(assessed), spatial_risk=sum(assessed),
                   spatial_risk_pct=round(100*sum(assessed)/len(assessed),3) if assessed else None)


def evaluate(root,out,name,limit):
    folder=out/name
    _,_,records,baseline=inputs(root,name)
    if limit:
        records=records[:limit]
    cfg=read(folder/"cache_config.json")
    if (cfg["baseline"]!=baseline["sha256"] or cfg["frames"]!=len(records)
            or cfg["crop_impl"]!=checksum(Path(__file__).with_name("recover_occluded_pose.py"))):
        raise ValueError("Crop cache no longer matches baseline or recovery code")
    # Only the ROI dimensions are read by replay. No synthetic pixels go into RTMO.
    canvas=np.broadcast_to(np.uint8(0),(baseline["height"],baseline["width"],3))
    truth,gt_hash=labels(root,name)
    report=[]
    with ExitStack() as stack:
        files={g:stack.enter_context((folder/f"poses_{g}.jsonl.tmp").open("w",encoding="utf8")) for g in "BC"}
        for f in records:
            i=f["frame"]
            raw=read(filename(folder,i))
            if raw["frame"]!=i:
                raise ValueError("Mismatched frame")
            groups=recover(f["tracks"],raw["candidates"],canvas)
            for g,file in files.items():
                for a,t in zip(f["tracks"],groups[g],strict=True):
                    if a["track_id"]!=t["track_id"] or a["box"]!=t["box"] or (a["valid_joints"]>=6 and a!=t):
                        raise ValueError("Unpaired intervention")
                file.write(json.dumps(dict(f,tracks=groups[g]),allow_nan=False,separators=(",",":"))+"\n")
            report.extend(audit(i,groups,truth[i],raw["candidates"]))
    if not limit and (len(report)!=baseline["stats"]["track_rows"] or
                      sum(r["A"]>=6 for r in report)!=baseline["stats"]["with_6_joints"]):
        raise ValueError("Baseline mismatch")
    if not report:
        raise ValueError("No tracked people. Increase --limit.")
    for g in "BC":
        (folder/f"poses_{g}.jsonl.tmp").replace(folder/f"poses_{g}.jsonl")
    export(folder/"frame_audit.csv",report)
    files=["frame_audit.csv","poses_B.jsonl","poses_C.jsonl","cache_config.json","runtime.json"]
    timing=[r["ms"] for r in report if r["ms"]>0]
    write_json(folder/"summary.json",dict(sequence=name,frames=len(records),gt_sha256=gt_hash,
               code_sha256=checksum(Path(__file__)),sha256={n:checksum(folder/n) for n in files},
               candidate_counts=dict(Counter(r["crop_status"] for r in report)),
               calls=len(timing),median_crop_ms=float(np.median(timing)) if timing else None,
               groups=list(stats(name,report,"all"))))
    print(name, "evaluated", len(report), "track rows",flush=True)
    return report


def summaries(out,results):
    rows=[]
    for name,data in {**results,"ALL":[r for seq in results.values() for r in seq]}.items():
        for subset,fn in (("all",lambda r:True),("height_lt200",lambda r:r["height"]<200),
                          ("height_ge200",lambda r:r["height"]>=200),
                          ("gt_matched",lambda r:r["gt_id"]>=0),
                          ("gt_initially_missing",lambda r:r["gt_id"]>=0 and r["A"]<6),
                          ("partial",lambda r:r["gt_id"]>=0 and .2<=r["visibility"]<.8)):
            rows.extend(stats(name,[r for r in data if fn(r)],subset))
        print(name, " ".join(f"{r['group']}={r['coverage_pct']:.2f}%" for r in rows
                             if r["sequence"]==name and r["subset"]=="all"))
    tag="comparison" if set(results)==set(SEQUENCES) else "comparison_"+"_".join(results)
    export(out/(tag+".csv"),rows)
    write_json(out/(tag+".json"),rows)
    plot(out/(tag+".png"),rows,[*results,"ALL"])
    write_json(out/(tag+"_checksums.json"),{ext:checksum(out/(tag+ext)) for ext in (".csv",".json",".png")})


def plot(path, rows, names):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1,2,figsize=(13.5,5.3))
    fig.subplots_adjust(left=.06,right=.98,top=.76,bottom=.20,wspace=.21)
    fig.text(.06,.91,"Skeleton recovery on fixed ByteTrack trajectories",
             weight="bold",fontsize=19,color="#173148")
    fig.text(.06,.84,"MOT development sequences    /    RTMO-s    /    6 or more valid joints per tracked person",
             fontsize=11,color="#485f73")
    colors=["#7491ac","#097e73","#c16a26"]
    labels=["A   Full frame","B   Crop fallback","C   Crop + spatial checks"]
    for ax,subset,label in zip(axes,["all","gt_matched"],["All tracked boxes","Matched pedestrian boxes only"]):
        xs=np.arange(len(names))
        for i,g in enumerate("ABC"):
            values=[next(r["coverage_pct"] for r in rows if r["sequence"]==seq and
                         r["subset"]==subset and r["group"]==g) for seq in names]
            bars=ax.bar(xs+(i-1)*.257,[v if v is not None else np.nan for v in values],
                        .234,color=colors[i],label=labels[i])
            ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=8,color="#173148")
        ax.set_ylim(0,105)
        ax.set_xticks(xs,["Pooled" if s=="ALL" else s for s in names],fontsize=10)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis="y",color="#e0e6eb")
        ax.set_axisbelow(True)
        ax.tick_params(length=0,labelcolor="#34485b",pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(label,loc="left",fontsize=12,weight="bold",color="#173148",pad=10)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower left",bbox_to_anchor=(.05,.06),
               ncol=3,frameon=False,fontsize=11)
    fig.text(.06,.027,"Coverage is not keypoint accuracy. The right panel uses one-to-one matches to annotated pedestrian boxes at IoU ≥ 0.50.",
             fontsize=10,color="#485f73")
    fig.savefig(path,dpi=170)
    plt.close(fig)


def verify(root,out,name,limit):
    folder=out/name
    summary=read(folder/"summary.json")
    for key,digest in summary["sha256"].items():
        if checksum(folder/key)!=digest:
            raise ValueError("Output hash mismatch: "+key)
    _,_,orig,_=inputs(root,name)
    if limit:
        orig=orig[:limit]
    if len(orig)!=summary["frames"] or labels(root,name)[1]!=summary["gt_sha256"]:
        raise ValueError("Source mismatch")
    for g in "BC":
        counts=Counter()
        with (folder/f"poses_{g}.jsonl").open(encoding="utf8") as fp:
            for ar,line in zip(orig,fp,strict=True):
                rec=json.loads(line)
                if ar["frame"]!=rec["frame"] or ar["timestamp_s"]!=rec["timestamp_s"]:
                    raise ValueError("Clock mismatch")
                for a,t in zip(ar["tracks"],rec["tracks"],strict=True):
                    if a["track_id"]!=t["track_id"] or a["box"]!=t["box"]:
                        raise ValueError("Changed ID or box")
                    if (a["valid_joints"]>=6 or t["source"]!="crop") and a!=t:
                        raise ValueError("Changed baseline")
                    k,s=np.array(t["keypoints"]),np.array(t["scores"])
                    if k.shape!=(17,2) or s.shape!=(17,) or not np.isfinite(k).all() or not np.isfinite(s).all():
                        raise ValueError("Invalid COCO pose")
                    if (s>=.3).tolist()!=t["mask"] or sum(t["mask"])!=t["valid_joints"]:
                        raise ValueError("Invalid mask")
                    counts.update(track_rows=1,adequate=int(t["valid_joints"]>=6),recovered=int(t["source"]=="crop"))
        expected=next(s for s in summary["groups"] if s["group"]==g)
        if any(expected[k]!=v for k,v in counts.items()):
            raise ValueError("Counts mismatch")
    print("PASS",name,len(orig),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=BASE)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--sequences",nargs="+",choices=SEQUENCES,default=SEQUENCES)
    parser.add_argument("--limit",type=int,default=0,help="Use first N frames in a separate smoke_N folder")
    mode=parser.add_mutually_exclusive_group()
    for option in ("status","verify","analyze-only","cache-only"):
        mode.add_argument("--"+option,action="store_true")
    args=parser.parse_args()
    out=args.output or args.root/"results/mot_crop_ablation_v1"
    if args.limit<0:
        parser.error("--limit cannot be negative")
    if args.limit:
        out=out/f"smoke_{args.limit}"
    print("Output:",out,flush=True)
    names=list(dict.fromkeys(args.sequences))
    if args.status or args.verify:
        for name in names:
            if args.verify:
                verify(args.root,out,name,args.limit)
                continue
            total=len(inspect_inputs(args.root,name)[2])
            total=min(args.limit or total,total)
            n=sum(1 for _ in (out/name/"crops").glob("*.json"))
            result=out/name/"summary.json"
            status=" ".join(f"{r['group']}={r['coverage_pct']:.2f}%" for r in read(result)["groups"]) if result.exists() else "pending evaluation"
            print(name,f"{n}/{total} cached",status)
        if args.verify:
            tag="comparison" if set(names)==set(SEQUENCES) else "comparison_"+"_".join(names)
            receipt=out/(tag+"_checksums.json")
            if receipt.exists() or set(names)==set(SEQUENCES):
                for ext,digest in read(receipt).items():
                    if checksum(out/(tag+ext))!=digest:
                        raise ValueError("Changed comparison file: "+ext)
                print("PASS",tag)
        return
    with lock(out):
        if not args.analyze_only:
            models=[]
            for name in names:
                collect(args.root,out,name,models,args.limit)
        if not args.cache_only:
            summaries(out,{name:evaluate(args.root,out,name,args.limit) for name in names})


if __name__=="__main__":
    main()
