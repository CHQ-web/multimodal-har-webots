"""Open-ScientistTwo development replay. Only output data products to the run folder."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from model import Geometry,HEIGHT,calibrate,timings,match,project,pair_scans
from real_data import table,checksum,write_json


def check(condition,msg):
    if not condition:
        raise ValueError(msg)


def quant(v):
    if not len(v):
        return None
    return [float(x) for x in np.percentile(v,[5,50,95])]


def stats(delta):
    dist = np.linalg.norm(delta,axis=1)
    return dict(n=len(dist),bias_y=float(delta[:,1].mean()),mae_y=float(abs(delta[:,1]).mean()),
                median=float(np.median(dist)),rmse=float(np.sqrt(np.mean(dist**2))),
                p95=float(np.percentile(dist,95)),within10=int((dist<=10).sum()))


def spatial(rows,geom,r,idx,out):
    a = np.array([int(t["frame"]) for t in rows])
    names = np.array([t["landmark"] for t in rows])
    k = np.array([int(t["beam"]) for t in rows])
    check(np.all(idx[a]>=0) and np.array_equal(idx[a],[int(t["scan"]) for t in rows]),"Wrong controls")
    xyz = np.column_stack((geom.cs[k]*r[idx[a],k,None],np.full(len(k),-HEIGHT)))
    delta = project(xyz,*geom.params)-np.array([[float(t["ref_u"]),float(t["ref_v"])] for t in rows])
    check(np.allclose(delta,np.array([[float(t["C_du"]),float(t["C_dv"])] for t in rows]),atol=1e-5),
          "Control projections do not reproduce C")
    cv,fit = calibrate(a,names,delta)
    new = delta+np.column_stack((np.zeros(len(a)),cv))
    details = [dict(frame=int(f),landmark=name,beam=int(k[i]),dy_fit_excluding_frame_and_landmark=cv[i],
                    old_dv=delta[i,1],new_dv=new[i,1],du=delta[i,0],old_px=np.linalg.norm(delta[i]),
                    new_px=np.linalg.norm(new[i])) for i,(f,name) in enumerate(zip(a,names))]
    table(out/"calibration.csv",details,list(details[0]))
    return dict(before=stats(delta),blocked_cv=stats(new),deploy_shift_px=fit,
                improved=int((abs(new[:,1])<abs(delta[:,1])).sum()),landmarks=len(set(names)))


def synchronize(meta,ids,t,rec,old,st,arr,prior,out):
    g = meta["scan"]
    length = round(g["time_increment"]*(g["beams"]-1)*1e9)
    live,near,late = timings(t,rec,st,arr,length)
    check(np.array_equal(pair_scans(t,rec,st,arr,0),old) and np.array_equal(live,prior),"Prior timing mismatch")
    check(np.all(np.diff(t)>0) and np.array_equal(ids,np.arange(len(t))),"Bad RGB order")
    report = {}
    for key,v in dict(header=old,online=live,offline=near,stale500=late).items():
        use = v>=0
        j = v[use]
        age = (t[use]-st[j]-length)/1e6
        mid = (t[use]-st[j]-length//2)/1e6
        report[key] = dict(paired=len(j),last_beam_age_ms=quant(age),abs_midpoint_ms=quant(abs(mid)),
                           future_end=int((age<0).sum()),late_arrival=int((arr[j]>rec[use]).sum()),
                           unavailable=int(((age<0)|(arr[j]>rec[use])).sum()))
    check(report["online"]["unavailable"]==0,"Future input")
    report.update(changed_from_header=int((old!=live).sum()),scan_duration_ms=length/1e6,
                  nominal_end_after_arrival=int((st+length>arr).sum()))
    with (out/"timing.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["frame","rgb_ns","rgb_received_ns","header","online","offline","stale500",
                    "online_first_ns","online_end_ns","online_received_ns","online_age_end_ms","offline_mid_age_ms"])
        for i,j in enumerate(live):
            w.writerow([i,t[i],rec[i],old[i],j,near[i],late[i],
                *([st[j],st[j]+length,arr[j],(t[i]-st[j]-length)/1e6] if j>=0 else [""]*4),
                (t[i]-st[near[i]]-length//2)/1e6 if near[i]>=0 else ""])
    return (live,near,late),report


def assess(cfg,out):
    paths = {k:Path(v["path"]) for k,v in cfg["files"].items()}
    for name,p in paths.items():
        check(checksum(p)==cfg["files"][name]["sha"],"Changed "+name)
    meta = json.loads(paths["model"].read_text())
    geom = Geometry(meta)
    ids,t,rec,old = np.loadtxt(paths["times"],delimiter=",",skiprows=1,usecols=(0,1,2,3),dtype=np.int64).T
    prior = np.loadtxt(paths["prior"],delimiter=",",skiprows=1,usecols=4,dtype=np.int64)
    with np.load(paths["scans"],allow_pickle=False) as z:
        r,valid,st,arr = (z[k] for k in ("raw","valid","stamp_ns","arrival_ns"))
    check(len(t)==13522 and r.shape==valid.shape==(38406,1081),"Wrong recording")
    (online,offline,late),sync = synchronize(meta,ids,t,rec,old,st,arr,prior,out)
    with paths["controls"].open(encoding="utf-8-sig") as f:
        spatial_report = spatial(list(csv.DictReader(f)),geom,r,online,out)
    shift = spatial_report["deploy_shift_px"]
    versions = {"C":(online,0,0),"corrected":(online,shift,0),"offline":(offline,shift,0),
                "stale500":(late,shift,0),"shift80":(online,shift,80)}
    counters = {v:Counter() for v in versions}
    history = {v:{} for v in versions}
    errors = {v:[] for v in versions}
    ages,ranges = [],[]
    n = 0
    with paths["poses"].open(encoding="utf8") as stream, (out/"matches.csv").open("w",encoding="utf-8-sig",newline="") as dest:
        w = csv.writer(dest)
        w.writerow(["frame","rgb_ns","track_id","box_x1","box_y1","box_x2","box_y2","scan","status",
           "start_beam","end_beam","beam","range_m","laser_x","laser_y","u","v","floor_u","floor_v",
           "score_cost","margin","beam_age_ms","ankle_error_px","C_status","offline_status","stale500_status","shift80_status"])
        for i,line in enumerate(stream):
            row = json.loads(line)
            check((i,int(t[i]),int(rec[i]),int(online[i]))==(row["frame"],row["rgb_ns"],row["arrival_ns"],row["scan_index"]),"Track/clock mismatch")
            tracks = row["tracks"]
            if not tracks:
                continue
            boxes = np.array([a["box"] for a in tracks])
            check(np.isfinite(boxes).all() and len({a["track_id"] for a in tracks})==len(tracks),"Invalid track")
            cache,results = {},{}
            for v,(idx,dy,dx) in versions.items():
                j = int(idx[i])
                if j<0:
                    results[v] = [("no_scan",None,None,None)]*len(tracks)
                    continue
                if j not in cache:
                    cache[j] = geom.clusters(r[j],valid[j])
                results[v] = match(boxes,cache[j],dy,dx)
                accepted = [q for a,q,_,_ in results[v] if a=="accepted"]
                check(len(accepted)==len(set(accepted)),"Shared cluster")
                counters[v]["frames_with_match"] += int(bool(accepted))
            for h,person in enumerate(tracks):
                tid = person["track_id"]
                ankles = [point for point,flag in zip(person["keypoints"][15:17],person["mask"][15:17]) if flag]
                extra = [""]*14
                common = all(idx[i]>=0 for idx,_,_ in versions.values())
                for v,(idx,dy,dx) in versions.items():
                    j = int(idx[i])
                    status,q,cost,margin = results[v][h]
                    counts = counters[v]
                    counts[status]+=1
                    counts["common_rows"]+=int(common)
                    counts["common_matches"]+=int(common and status=="accepted")
                    counts["with_ankle"]+=int(bool(ankles))
                    if q is None:
                        continue
                    a,b,k,dist,lx,ly,u,vv,fu,fv = cache[j][q]
                    u,vv,fu,fv = u+dx,vv+dy,fu+dx,fv+dy
                    age = (int(t[i])-int(st[j])-round(k*meta["scan"]["time_increment"]*1e9))/1e6
                    err = float(np.linalg.norm(np.asarray(ankles)-[u,vv],axis=1).min()) if ankles else None
                    if v=="corrected":
                        extra = [int(a),int(b),int(k),dist,lx,ly,u,vv,fu,fv,cost,margin,age,err]
                    if status!="accepted":
                        continue
                    if v=="corrected":
                        check(0<=age<=50 and arr[j]<=rec[i],"Noncausal beam")
                        ages.append(age)
                        ranges.append(dist)
                    if err is not None:
                        errors[v].append(err)
                    prev = history[v].get(tid)
                    if prev and prev[0]==i-1 and t[i]-t[i-1]<=150_000_000:
                        counts["consecutive"]+=1
                        counts["range_jump_gt_0_5m"]+=int(abs(dist-prev[1])>.5)
                    history[v][tid] = (i,dist)
                w.writerow([i,t[i],tid,*boxes[h],online[i],results["corrected"][h][0],*extra,
                           *[results[v][h][0] for v in ("C","offline","stale500","shift80")]])
                n+=1
    check(i+1==len(t) and n==33165,"Incomplete run")
    report = {}
    for v,counts in counters.items():
        status_keys = ("accepted","small_or_cut","no_candidate","ambiguous","conflict_or_cost","no_scan")
        check(sum(counts[k] for k in status_keys)==n,"Status mismatch")
        report[v] = dict(counts,tracks_matched=len(history[v]),coverage=counts["accepted"]/n,
              common_coverage=counts["common_matches"]/counts["common_rows"],
              matched_with_ankle=len(errors[v]),ankle_distance_px=quant(errors[v]),
              range_jump_rate=counts["range_jump_gt_0_5m"]/max(1,counts["consecutive"]))
    return dict(sequence=meta["sequence"],camera_frames=len(t),scans=len(st),track_rows=n,
                verified_for_fusion=False,ground_truth_pairs=False,calibration=spatial_report,
                timing=sync,association=report,beam_age_ms=quant(ages),distance_m=quant(ranges),
                coverage=report["corrected"]["coverage"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode",choices=["full"],required=True)
    p.add_argument("--split",choices=["validation"],required=True)
    p.parse_args()
    cfg = json.loads(Path("config.json").read_text())
    out = Path.cwd().parent/("pass2" if (Path.cwd().parent/"pass1/summary.json").exists() else "pass1")
    out.mkdir()
    result = assess(cfg,out)
    result["products"] = {p.name:checksum(p) for p in out.iterdir()}
    write_json(out/"summary.json",result)
    print(json.dumps(result,allow_nan=False))
