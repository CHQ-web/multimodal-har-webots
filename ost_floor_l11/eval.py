"""OST full replay on frozen corrected poses and decisions, without labels."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from semantic2d_calibration import transform_to_root
from geometry import Geometry, project, HEIGHT
from splitter import leg_metrics
from temporal import History,accumulate,select
from uncertainty import SIZES,LegHistory,evaluate
from model import Background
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
    with files["l10"].open(encoding="utf-8-sig") as f:
        ten=list(csv.DictReader(f))
    if len(ten)!=len(base):
        raise ValueError("Incompatible L10")
    rows,pose,radar,logs=[],[],[],[]
    history=History(bg)
    memory=LegHistory()
    recovered=[]
    pred_age=[]
    with files["pose"].open(encoding="utf8") as f:
        for i,frame in enumerate(map(json.loads,f)):
            used={g:set() for g in SIZES}
            for p in frame["tracks"]:
                index=len(rows)
                r=base[index]
                for source in (gates[index],ten[index]):
                    if any(r[k]!=source[k] for k in set(r)&set(source)):
                        raise ValueError("Frozen inputs misaligned")
                    r.update(source)
                j=frame["scan_index"]
                if (i!=frame["frame"] or (i,p["track_id"],j,frame["rgb_ns"])!=
                        tuple(int(r[k]) for k in ("frame","track_id","scan","rgb_ns"))):
                    raise ValueError("Misaligned pose")
                out={k:r[k] for k in ("frame","track_id","rgb_ns","scan","beam","L5","L8","L10-D","L10-D_beam")}
                pose.append(np.column_stack([p["keypoints"],p["scores"],p["mask"]]))
                filled,ages=memory.update(p,frame["rgb_ns"])
                recovered.append(np.column_stack([filled['keypoints'],filled['scores'],filled['mask']]))
                pred_age.append(ages)
                out.update(filled=int(np.count_nonzero(ages)),max_gap_ms=float(ages.max()*1000),
                           pairs=sum(int(bool(p['mask'][q] and p['mask'][q+2])) for q in (13,14)),
                           pairs_after=sum(int(bool(filled['mask'][q] and filled['mask'][q+2])) for q in (13,14)))
                features=np.zeros((4,4))
                for group in SIZES:
                    out.update({group:'prior_reject',group+'_beam':'',group+'_weight':0.})
                if r['L5']=='accept':
                    a,b,k=(int(r[x]) for x in ("start_beam","end_beam","beam"))
                    if not (j>=0 and (a+b)//2==k and bg.valid[j,a:b+1].all()
                            and bg.sa[j]<=frame["arrival_ns"] and
                            bg.st[j]+round((len(cs)-1)*s["time_increment"]*1e9)<=frame["rgb_ns"]):
                        raise ValueError("Invalid parent")
                    scores,diag=evaluate(r,p,filled,history,geom,cfg['shift'],s['time_increment'],
                                         project,HEIGHT,leg_metrics,accumulate,select)
                    diag['row']=np.full(len(diag['beam']),index,np.int32)
                    logs.append(diag)
                    for q,(group,entry) in enumerate(scores.items()):
                        out[group]=entry['action']
                        out.update({group+'_'+k:v for k,v in entry.items() if k!='action'})
                        if entry['action']=='accept':
                            t=entry['beam']
                            w=entry['weight']
                            if not (a<=t<=b and t not in used[group] and .55<=w<=1 and 0<=entry['age']<=50):
                                raise ValueError("Invalid return")
                            used[group].add(t)
                            features[q]=[w*entry['x'],w*entry['y'],w*entry['dist'],w]
                radar.append(features)
                rows.append(out)
    if i+1!=cfg["frames"] or len(rows)!=len(base) or len(base)!=cfg["rows"]:
        raise ValueError("Incomplete replay")
    table(dst/"decisions.csv",rows,list(dict.fromkeys(k for r in rows for k in r)))
    np.savez_compressed(dst/"evidence.npz",**{k:np.concatenate([d[k] for d in logs]) for k in logs[0]})
    np.savez_compressed(dst/"features.npz",pose_xycm=np.asarray(pose,np.float32),
                        recovered_xycm=np.asarray(recovered,np.float32),age_s=np.asarray(pred_age,np.float32),
                        radar_wx_wy_wr_w=np.asarray(radar,np.float32),groups=np.array(list(SIZES)),
                        keys=np.array([[r["frame"],r["track_id"],r["rgb_ns"]] for r in rows],np.int64))
    groups={}
    for g in ("L8","L10-D",*SIZES):
        counts=Counter(r[g] for r in rows)
        groups[g]=dict(accepted=counts["accept"],coverage=counts["accept"]/len(rows),actions=counts)
    return dict(rows=len(rows),groups=groups,l11d_coverage=groups["L11-D"]["coverage"],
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
