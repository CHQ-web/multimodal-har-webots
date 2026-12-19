"""Frozen Semantic2D window builder. Development only. No annotation input."""
import argparse
from collections import defaultdict, Counter
import csv
import json
from pathlib import Path
import numpy as np

from real_data import checksum, table, write_json
from model import GROUPS, LIMIT, grids, overlap, features, motion, pose_quality, transitions, longest_missing


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def load(paths):
    by_id = defaultdict(list)
    with paths["poses"].open(encoding="utf8") as poses, paths["decisions"].open(encoding="utf-8-sig") as decisions, \
            paths["matches"].open(encoding="utf-8-sig") as matches, paths["index"].open(encoding="utf-8-sig") as index:
        ds,ms,images = (csv.DictReader(f) for f in (decisions,matches,index))
        for f,line in enumerate(poses):
            frame = json.loads(line)
            idx = next(images)
            t,j = frame["rgb_ns"],frame["scan_index"]
            check(f==frame["frame"]==int(idx["frame"]) and (t,j)==(int(idx["rgb_ns"]),int(idx["scan_index"])),"Image clock")
            people = frame["tracks"]
            boxes = [np.asarray(p["box"],float) for p in people]
            for i,p in enumerate(people):
                tid = p["track_id"]
                d,m = next(ds),next(ms)
                for item in (d,m):
                    check((f,t,tid,j)==tuple(int(item[k]) for k in ("frame","rgb_ns","track_id","scan")),"Row alignment")
                check(np.allclose(boxes[i],[float(m[k]) for k in ("box_x1","box_y1","box_x2","box_y2")]),"Box changed")
                flags = [d[g]=="accept" for g in GROUPS]
                check(flags[0]==(m["status"]=="accepted") and (flags[0] or not any(flags)),"Gate mismatch")
                laser,beam = [0.]*6,-1
                if flags[0]:
                    check(d["beam"]==m["beam"] and d["range_m"]==m["range_m"] and j>=0,"Laser mismatch")
                    beam = int(m["beam"])
                    laser = [float(m[k]) for k in ("range_m","laser_x","laser_y","score_cost","margin","beam_age_ms")]
                    check(0<=laser[-1]<=50 and .5<=laser[0]<=12,"Noncausal or invalid beam")
                by_id[tid].append((f,t,j,boxes[i],p["keypoints"],p["scores"],p["mask"],flags,laser,beam,
                                   overlap(boxes[i],boxes[:i]+boxes[i+1:])))
        check(all(next(it,None) is None for it in (ds,ms,images)) and f==13521 and
              sum(map(len,by_id.values()))==33165,"Incomplete input")
    return by_id


def build(paths,out):
    tracks = load(paths)
    rows,excluded,flags_log = [],[],[]
    arrays = defaultdict(list)
    for tid,records in sorted(tracks.items()):
        frame,t,j,b,xy,scores,vis,gates,laser,beam,occluded = map(np.asarray,zip(*records))
        check(np.all(np.diff(frame)>0) and np.isin(vis,[0,1]).all(),"Duplicate observation or mask")
        pose = features(b,xy,scores,vis.astype(bool))
        trans = transitions(b,pose,frame,t)
        for clock,idx,age in grids(t):
            key = f"T{tid:04d}_{int(clock[0])}"
            base = dict(window_id=key,track_id=tid,start_ns=int(clock[0]),end_ns=int(clock[-1]),
                        start_frame=int(frame[idx[0]]),end_frame=int(frame[idx[-1]]),
                        unique_frames=len(np.unique(idx)),max_age_ms=round(float(age.max())/1e6,4))
            check(np.all(age>=0),"Future sampled")
            if age.max()>LIMIT:
                excluded.append(dict(**base,reason="track_observation_older_than_100ms"))
                continue
            # Include native transitions between sampled frames, even if skipped by the grid.
            lo,hi = int(idx[0]),int(idx[-1])+1
            changes = slice(lo+1,hi)
            flags = {k:int(v[changes].sum()) for k,v in trans.items()}
            boundary = lo>0 and any(trans[k][lo] for k in ("gap","box_jump","pose_jump"))
            crowded = occluded[lo:hi]>.35
            basic,strict = pose_quality(pose[idx])
            risks = [k for k in ("gap","box_jump","pose_jump") if flags[k]]
            if boundary:
                risks.append("boundary")
            if crowded.any():
                risks.append("overlap")
            if flags["unobserved"]>(hi-lo-1)*.5:
                risks.append("weak_pose")
            for h in range(lo,hi):
                reasons = [k for k in ("gap","box_jump","pose_jump") if trans[k][h]]
                if occluded[h]>.35:
                    reasons.append("overlap")
                if reasons:
                    flags_log.append(dict(window_id=key,frame=int(frame[h]),prev_frame=int(frame[h-1]) if h else -1,
                                         step=int(np.searchsorted(idx,h)),flags="|".join(reasons)))
            row = dict(**base,native_observations=hi-lo,good_pose_steps=basic,pose_qc=int(strict),
                       id_review=int(bool(risks)),risks="|".join(risks),overlap_frames=int(crowded.sum()),
                       boundary=int(boundary),**flags)
            features_l = laser[idx].astype(np.float32)
            features_l[:,5] += age/1e6
            features_l[~gates[idx,0]] = 0
            native = np.unique(idx)
            for g,name in enumerate(GROUPS):
                mask = gates[idx,g]
                row[name+"_steps"] = int(mask.sum())
                row[name+"_unique"] = int(gates[native,g].sum())
                row[name+"_max_gap"] = longest_missing(mask)
                row[name+"_fresh50"] = int((mask&(features_l[:,5]<=50)).sum())
            for k,x in dict(X=pose[idx],motion=motion(b[idx]),boxes=b[idx].astype(np.float32),frame=frame[idx],
                            grid_ns=clock,rgb_ns=t[idx],scan=j[idx],beam=beam[idx],track_id=tid,window_id=key,
                            lidar=features_l,lidar_mask=gates[idx],source_new=np.r_[True,np.diff(idx)>0],
                            id_review=bool(risks),pose_qc=strict).items():
                arrays[k].append(x)
            rows.append(row)
    data = {k:np.stack(v) for k,v in arrays.items()}
    check(len(rows)==674 and len(set(data["window_id"]))==len(rows),"Sampling drift")
    check(all(np.isfinite(data[k]).all() for k in ("X","motion","lidar","boxes")),"Nonfinite array")
    check((data["lidar_mask"][:,:,0]==(data["beam"]>=0)).all(),"Mask drift")
    check((data["grid_ns"]>=data["rgb_ns"]).all() and (data["grid_ns"]-data["rgb_ns"]).max()<=LIMIT,"Clock drift")
    np.savez_compressed(out/"windows.npz",**data,groups=np.array(GROUPS),
                        lidar_fields=np.array(["range_m","laser_x","laser_y","cost","margin","age_at_grid_ms"]))
    for filename,records in [("windows",rows),("excluded",excluded),("identity_events",flags_log)]:
        table(out/(filename+".csv"),records,list(records[0]))
    stats = []
    mask = data["lidar_mask"]
    for g,name in enumerate(GROUPS):
        count = mask[:,:,g].sum(1)
        unique = data["source_new"]
        native_count = (mask[:,:,g]&unique).sum(1)
        half = count>=16
        good = half & ~data["id_review"] & data["pose_qc"]
        stats.append(dict(group=name,steps=int(count.sum()),step_coverage=float(mask[:,:,g].mean()),
                          unique_observations=int(native_count.sum()),unique_coverage=float(native_count.sum()/unique.sum()),
                          half_unique_windows=int((native_count*2>=unique.sum(1)).sum()),
                          no_return=int((count==0).sum()),half_windows=int(half.sum()),
                          full_windows=int((count==32).sum()),half_ids=len(np.unique(data["track_id"][half])),
                          half_fresh50=sum(r[name+"_fresh50"]>=16 for r in rows),
                          low_risk_pose_qc_half=int(good.sum())))
    table(out/"coverage.csv",stats,list(stats[0]))
    return dict(sequence="2024-04-04-12-16-41",development_only=True,labels_included=False,
                verified_for_fusion=False,source_tracks=len(tracks),windows=len(rows),
                tracks=len(np.unique(data["track_id"])),excluded=len(excluded),low_risk=int((~data["id_review"]).sum()),
                review=int(data["id_review"].sum()),pose_qc=int(data["pose_qc"].sum()),
                pose_basic=int(sum(r["good_pose_steps"]>=16 for r in rows)),
                low_risk_pose_qc=int((~data["id_review"]&data["pose_qc"]).sum()),
                risks=Counter(k for r in rows for k in r["risks"].split("|") if k),
                distinct_per_window_sum=int(data["source_new"].sum()),distinct_rgb=len(np.unique(data["frame"])),
                coverage=stats,shapes={k:list(v.shape) for k,v in data.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",required=True,choices=["full"])
    parser.add_argument("--split",required=True,choices=["validation"])
    parser.parse_args()
    paths = {}
    for k,v in json.loads(Path("config.json").read_text())["files"].items():
        paths[k] = Path(v["path"])
        check(checksum(paths[k])==v["sha"],"Source mismatch "+k)
    dest = Path.cwd().parent/("pass2" if (Path.cwd().parent/"pass1").exists() else "pass1")
    dest.mkdir()
    summary = build(paths,dest)
    summary["products"] = {p.name:checksum(p) for p in sorted(dest.iterdir())}
    write_json(dest/"summary.json",summary)
    print(json.dumps(summary,allow_nan=False))
