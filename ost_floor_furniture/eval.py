"""OST full replay on frozen corrected poses and decisions, without labels."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from semantic2d_calibration import transform_to_root
from model import Background, decide
from real_data import table, checksum, write_json


def replay(cfg,dst):
    files={}
    for k,v in cfg["files"].items():
        files[k]=Path(v["path"])
        if checksum(files[k])!=v["sha"]:
            raise ValueError("Input changed: "+k)
    meta=json.loads(files["sensors"].read_text(encoding="utf8"))
    s=meta["scan"]
    tf,path=transform_to_root(meta["tf_static"],s["frame"])
    if (path[-1]!="base_link" or meta["sequence"]!=cfg["sequence"]
            or meta["hashes"]["scans.npz"]!=cfg["files"]["scans"]["sha"]):
        raise ValueError("Mismatched sensors")
    angle=s["angle_min"]+np.arange(s["beams"])*s["angle_increment"]
    cs=np.column_stack([np.cos(angle),np.sin(angle)])
    with np.load(files["scans"]) as a, np.load(files["odom"]) as z:
        bg=Background(a["raw"],a["valid"],a["stamp_ns"],a["arrival_ns"],cs,tf,z["times"],z["values"])
    with files["prior"].open(encoding="utf-8-sig") as f:
        base=list(csv.DictReader(f))
    rows=[]
    pose=[]
    radar=[]
    with files["pose"].open(encoding="utf8") as f:
        for i,frame in enumerate(map(json.loads,f)):
            for p in frame["tracks"]:
                r=base[len(rows)]
                j=frame["scan_index"]
                if (i!=frame["frame"] or (i,p["track_id"],j,frame["rgb_ns"])!=
                        tuple(int(r[k]) for k in ("frame","track_id","scan","rgb_ns"))):
                    raise ValueError("Misaligned rows")
                out={k:r[k] for k in ("frame","track_id","rgb_ns","scan","beam","L5")}
                out.update(L6="prior_reject",L7="prior_reject",L8="prior_reject",weight=0.)
                pose.append(np.column_stack([p["keypoints"],p["scores"],p["mask"]]))
                if r["L5"]=="accept":
                    a,b,k=(int(r[x]) for x in ("start_beam","end_beam","beam"))
                    if not (j>=0 and (a+b)//2==k and bg.valid[j,a:b+1].all()
                            and bg.sa[j]<=frame["arrival_ns"] and bg.st[j]<=frame["rgb_ns"]):
                        raise ValueError("Invalid proposal")
                    pts=bg.xy(j,slice(a,b+1))
                    if not np.allclose(pts[k-a],[float(r["laser_x"]),float(r["laser_y"])]):
                        raise ValueError("Beam changed")
                    out.update(decide(r,p,float(np.linalg.norm(pts[0]-pts[-1])),*bg.votes(j,pts)))
                w=out["weight"]
                radar.append([w*float(r[x]) for x in ("laser_x","laser_y","range_m")]+[w]
                             if w else [0.]*4)
                rows.append(out)
    if i+1!=cfg["frames"] or len(rows)!=len(base) or len(base)!=cfg["rows"]:
        raise ValueError("Incomplete replay")
    table(dst/"decisions.csv",rows,list(dict.fromkeys(k for r in rows for k in r)))
    np.savez_compressed(dst/"features.npz",pose_xycm=np.asarray(pose,np.float32),
                        radar_wx_wy_wr_w=np.asarray(radar,np.float32),
                        keys=np.array([[r["frame"],r["track_id"],r["rgb_ns"]] for r in rows],np.int64))
    groups={}
    for g in ("L5","L6","L7","L8"):
        counts=Counter(r[g] for r in rows)
        groups[g]=dict(accepted=counts["accept"],coverage=counts["accept"]/len(rows),actions=counts)
    return dict(rows=len(rows),groups=groups,l8_coverage=groups["L8"]["coverage"],
                status="development",floor=cfg["floor"],verified_for_fusion=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["full"],required=True)
    parser.add_argument("--split",choices=["validation"],required=True)
    parser.parse_args()
    root=Path.cwd().parent
    dst=root/("pass2" if (root/"pass1").exists() else "pass1")
    dst.mkdir()
    summary=replay(json.loads(Path("config.json").read_text(encoding="utf8")),dst)
    summary["products"]={f.name:checksum(f) for f in sorted(dst.iterdir())}
    write_json(dst/"summary.json",summary)
    print(json.dumps(summary,allow_nan=False))
