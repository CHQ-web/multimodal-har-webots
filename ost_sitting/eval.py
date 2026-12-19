"""Development replay. Labels are used for evaluation after all proposals are frozen."""
import argparse
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

from real_data import checksum,write_json,table
from geometry import Geometry
from score import review,classify,summarize
from model import recover,shank_match
from window_ops import pose_quality,features

METHODS=("original","pose_only","range_only","combined")


def check(cond,msg):
    if not cond:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def infer(files,a,dest):
    meta=read(files["meta"])
    geom=Geometry(meta)
    dy=read(files["calib"])["calibration"]["deploy_shift_px"]
    with np.load(files["scans"],allow_pickle=False) as z:
        raw,valid,st,arr=(z[k] for k in ("raw","valid","stamp_ns","arrival_ns"))
    cache=defaultdict(dict)
    for name,p in files.items():
        if name.startswith("block_"):
            for v in read(p):
                cache[v["frame"]][v["track_id"]]=v
    check(sum(map(len,cache.values()))==read(files["cache"])["crops"],"Invalid cache count")
    required=set(a["frame"].ravel().tolist())
    required.update(c["frame"] for c in read(files["cards"])["cases"])
    baseline={}
    for d in rows(files["decisions"]):
        f=int(d["frame"])
        if f in required:
            baseline[f,int(d["track_id"])]=d
    preds={}
    details=[]
    with files["poses"].open(encoding="utf8") as stream:
        for f,line in enumerate(stream):
            if f not in required:
                continue
            obs=json.loads(line)
            people=obs["tracks"]
            boxes=np.array([p["box"] for p in people])
            j=obs["scan_index"]
            check(f==obs["frame"] and j>=0 and arr[j]<=obs["arrival_ns"],"Scan pairing")
            clusters=geom.clusters(raw[j],valid[j])
            poses,status=recover(people,cache[f])
            enhanced=features(boxes,np.array([p[:,:2] for p in poses]),np.array([p[:,2] for p in poses]),
                              np.array([p[:,2]>=.3 for p in poses]))
            original=[np.column_stack((p["keypoints"],np.where(p["mask"],p["scores"],0))) for p in people]
            frozen=[baseline[f,p["track_id"]] for p in people]
            locked=[int(d["beam"]) if d["L5"]=="accept" else -1 for d in frozen]
            extra0=shank_match(boxes,original,clusters,dy,locked)
            extra1=shank_match(boxes,poses,clusters,dy,locked)
            for choices in [extra0,extra1]:
                beams=[int(clusters[q,2]) if q>=0 else l for q,l in zip(choices,locked)]
                check(sum(k>=0 for k in beams)==len(set(beams)-{-1}),"Shared beam")
            for i,(p,d) in enumerate(zip(people,frozen)):
                tid=p["track_id"]
                check(int(d["scan"])==j and int(d["rgb_ns"])==obs["rgb_ns"],"Clock mismatch")
                before=sum(p["mask"])
                after=int(enhanced[i,:,3].sum())
                check(status[i]!="context" or before<6<=after,"Wrong replacement")
                beams=[]
                for q in (extra0[i],extra1[i]):
                    beams.append(int(clusters[q,2]) if q>=0 else locked[i])
                k=beams[1]
                laser=np.zeros(5,np.float32)
                if k>=0:
                    age=(obs["rgb_ns"]-int(st[j])-round(k*meta["scan"]["time_increment"]*1e9))/1e6
                    check(0<=age<=50 and valid[j,k],"Invalid beam")
                    laser[:]=[raw[j,k],*(geom.cs[k]*raw[j,k]),age,int(locked[i]<0)]
                preds[f,tid]=(enhanced[i],locked[i],*beams,laser)
                details.append(dict(frame=f,track_id=tid,scan=j,pose_before=before,pose_after=after,reason=status[i],
                     L1_status=d["status"],original=locked[i],range_only=beams[0],combined=k,range_m=float(laser[0]),
                     new_beam=int(locked[i]<0 and k>=0)))
    table(dest/"predictions.csv",details,list(details[0]))
    return preds,details


def evaluate(files,a,out):
    preds,details=infer(files,a,out)
    N=len(a["track_id"])
    X=a["X"].copy()
    beams=np.full((N,32,3),-1,np.int32)
    laser=np.zeros((N,32,5),np.float32)
    for i,tid in enumerate(a["track_id"]):
        for h,f in enumerate(a["frame"][i]):
            x,old,r,c,l=preds[int(f),int(tid)]
            check((old>=0)==bool(a["lidar_mask"][i,h,4]),"L5 baseline mismatch")
            if old>=0:
                check(old==a["beam"][i,h],"Different L5 beam")
            if X[i,h,:,3].sum()<6 and x[:,3].sum()>=6:
                X[i,h]=x
            beams[i,h]=[old,r,c]
            if c>=0:
                laser[i,h]=l
                laser[i,h,3]+=(a["grid_ns"][i,h]-a["rgb_ns"][i,h])/1e6
    np.savez_compressed(out/"recovered.npz",window_id=a["window_id"],X=X,beams=beams,combined_lidar=laser,
                        beam_columns=["original","range_only","combined"],
                        fields=["range_m","x_m","y_m","age_ms","is_new"])
    # No action label, reviewer choice or true beam is passed to the algorithms.
    labels={r["window_id"]:r for r in rows(files["labels"])}
    check(len(labels)==N==674,"Label mismatch")
    by_class=[]
    windows=[]
    group_keys=defaultdict(set)
    for i,key in enumerate(a["window_id"]):
        r=labels[key]
        check(int(r["track_id"])==a["track_id"][i] and r["manifest"]==checksum_cached,"Key mismatch")
        if r["identity"]!="Same" or r["action"] not in ("Walking","Standing","Sitting"):
            continue
        label=r["action"]
        good0,q0=pose_quality(a["X"][i])
        good1,q1=pose_quality(X[i])
        check(q0==a["pose_qc"][i] and good0<=good1,"Pose drift")
        group_keys[label].update((int(f),int(a["track_id"][i])) for f in a["frame"][i])
        line=dict(number=i+1,window_id=key,track_id=int(a["track_id"][i]),action=label,
                  pose_before=good0,pose_after=good1,qc_before=int(q0),qc_after=int(q1))
        for name,q,col in zip(METHODS,[q0,q1,q0,q1],[0,0,1,2]):
            mask=beams[i,:,col]>=0
            line[name+"_steps"]=int(mask.sum())
            line[name+"_joint"]=int(q and mask.sum()>=16)
        windows.append(line)
    table(out/"window_audit.csv",windows,list(windows[0]))
    for label in ("Walking","Standing","Sitting"):
        group=[r for r in windows if r["action"]==label]
        rows_native=[d for d in details if (d["frame"],d["track_id"]) in group_keys[label]]
        for name in METHODS:
            suffix="after" if name in ("pose_only","combined") else "before"
            gate="original" if name=="pose_only" else name
            joint=[d for d in group if d[name+"_joint"]]
            by_class.append(dict(action=label,method=name,windows=len(group),unique_rows=len(rows_native),
              pose_rows=sum(d["pose_"+suffix]>=6 for d in rows_native),
              pose_qc=sum(r["qc_"+suffix] for r in group),
              lidar_rows=sum(d[gate]>=0 for d in rows_native),
              lidar_half=sum(r[name+"_steps"]>=16 for r in group),
              joint_windows=len(joint),joint_ids=len(set(r["track_id"] for r in joint))))
    table(out/"ablation.csv",by_class,list(by_class[0]))
    sitting=[r for r in windows if r["action"]=="Sitting"]
    check(len(sitting)==166 and by_class[8]["joint_windows"]==1 and by_class[8]["pose_qc"]==20,
          "Sitting reference changed")
    refs=review(files["human"],files["cards"],"human")
    hits={g:Counter() for g in ("original","range_only","combined")}
    audit=[]
    for num,(case,label,targets) in sorted(refs.items()):
        pair=case["frame"],case["track_id"]
        pred=preds[pair]
        result=dict(card=num,frame=pair[0],track_id=pair[1],label=label,in_sitting=int(pair in group_keys["Sitting"]))
        for g,k in zip(hits,pred[1:4]):
            result[g]=classify(label,targets,k if k>=0 else None)
            hits[g][result[g]]+=1
            result[g+"_beam"]=k
        audit.append(result)
    table(out/"blind_cards.csv",audit,list(audit[0]))
    checks={g:summarize(c) for g,c in hits.items()}
    check(len(refs)==48 and checks["original"]["correct"]==7 and checks["original"]["assigned"]==25,"Card drift")
    seated=[d for d in details if (d["frame"],d["track_id"]) in group_keys["Sitting"]]
    table(out/"sitting_observations.csv",seated,list(seated[0]))
    return dict(results=by_class,card_scores=checks,sitting_cards=sum(d["in_sitting"] for d in audit),
                sitting_pose=Counter(d["reason"] for d in seated),sitting_l1=Counter(d["L1_status"] for d in seated),
                sitting_new=Counter(d["L1_status"] for d in seated if d["new_beam"]),
                sitting_windows=by_class[-1]["joint_windows"],verified_for_fusion=False,development_only=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["full"],required=True)
    p.add_argument("--split",choices=["validation"],required=True)
    p.parse_args()
    paths={}
    for name,v in read(Path("config.json"))["files"].items():
        paths[name]=Path(v["path"])
        check(checksum(paths[name])==v["sha"],"File changed "+name)
    checksum_cached=checksum(paths["windows"])
    dest=Path.cwd().parent/("pass2" if (Path.cwd().parent/"pass1").exists() else "pass1")
    dest.mkdir()
    with np.load(paths["windows"],allow_pickle=False) as z:
        result=evaluate(paths,{k:z[k] for k in z.files},dest)
    result["products"]={f.name:checksum(f) for f in sorted(dest.iterdir())}
    write_json(dest/"summary.json",result)
    print(json.dumps(result,allow_nan=False))
