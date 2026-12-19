"""OST full replay on frozen corrected poses and decisions, without labels."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from semantic2d_calibration import transform_to_root
from geometry import Geometry, project, HEIGHT
from splitter import refine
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
    with files["gates"].open(encoding="utf-8-sig") as f:
        gates=list(csv.DictReader(f))
    geom=Geometry(json.loads(files["model"].read_text(encoding="utf8")))
    if not np.allclose(geom.cs,cs) or len(gates)!=len(base):
        raise ValueError("Incompatible inputs")
    rows,children,pose,radar=[],[],[],[]
    with files["pose"].open(encoding="utf8") as f:
        for i,frame in enumerate(map(json.loads,f)):
            used=set()
            for p in frame["tracks"]:
                r,d=base[len(rows)],gates[len(rows)]
                j=frame["scan_index"]
                if (any(r[k]!=d[k] for k in set(r)&set(d)) or i!=frame["frame"] or
                        (i,p["track_id"],j,frame["rgb_ns"])!=
                        tuple(int(r[k]) for k in ("frame","track_id","scan","rgb_ns"))):
                    raise ValueError("Misaligned rows")
                r.update(d)
                out={k:r[k] for k in ("frame","track_id","rgb_ns","scan","beam","L5","L6","L7","L8")}
                out.update(L9="prior_reject",parts=0,new_beam="",changed=0,w9=0.)
                pose.append(np.column_stack([p["keypoints"],p["scores"],p["mask"]]))
                feature=[0.]*4
                if r['L5']=='accept':
                    a,b,k=(int(r[x]) for x in ("start_beam","end_beam","beam"))
                    if not (j>=0 and (a+b)//2==k and bg.valid[j,a:b+1].all()
                            and bg.sa[j]<=frame["arrival_ns"] and bg.st[j]<=frame["rgb_ns"]):
                        raise ValueError("Invalid proposal")
                    action,best,parts=refine(r,p,bg,geom,cfg["shift"],s["angle_increment"],
                                             s["time_increment"],decide,project,HEIGHT)
                    out.update(L9=action,parts=max(len(parts),1))
                    for part in parts:
                        children.append(dict(frame=i,track_id=p['track_id'],scan=j,chosen=int(part is best),**part))
                    if best:
                        beam=best["beam"]
                        w=best["score"]
                        age=(int(r['rgb_ns'])-int(bg.st[j])-round(beam*s['time_increment']*1e9))/1e6
                        if not (a<=best["start"]<=beam<=best["end"]<=b and beam not in used
                                and 0<=age<=50 and .55<=w<=1 and action=="accept"):
                            raise ValueError("Invalid reselection")
                        used.add(beam)
                        x,y=bg.xy(j,beam)
                        dist=float(bg.raw[j,beam])
                        out.update(new_beam=beam,new_start=best["start"],new_end=best["end"],
                                   x9=x,y9=y,distance9=dist,w9=w,changed=int(beam!=k),age9_ms=age)
                        feature=[w*x,w*y,w*dist,w]
                radar.append(feature)
                rows.append(out)
    if i+1!=cfg["frames"] or len(rows)!=len(base) or len(base)!=cfg["rows"]:
        raise ValueError("Incomplete replay")
    if children:
        table(dst/"children.csv",children,list(dict.fromkeys(k for r in children for k in r)))
    table(dst/"decisions.csv",rows,list(dict.fromkeys(k for r in rows for k in r)))
    np.savez_compressed(dst/"features.npz",pose_xycm=np.asarray(pose,np.float32),
                        radar_wx_wy_wr_w=np.asarray(radar,np.float32),
                        keys=np.array([[r["frame"],r["track_id"],r["rgb_ns"]] for r in rows],np.int64))
    groups={}
    for g in ("L6","L7","L8","L9"):
        counts=Counter(r[g] for r in rows)
        groups[g]=dict(accepted=counts["accept"],coverage=counts["accept"]/len(rows),actions=counts)
    return dict(rows=len(rows),groups=groups,l9_coverage=groups["L9"]["coverage"],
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
