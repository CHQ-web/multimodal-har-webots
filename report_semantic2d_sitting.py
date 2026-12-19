"""Independent audit of newly proposed beams. Do not show model choices on blind cards."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

from semantic2d_sitting_cache import WINDOWS,RGB
from semantic2d_blind import render
from semantic2d_review_page import PAGE
from ost_lidar.score import review,classify,summarize
from ost_semantic2d.model import Geometry,project
from real_data import checksum,table,write_json
from safer_quality import read,require


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def verify_run(root):
    proof=read(root/"verification.json")
    require(proof["status"]=="PASS" and proof["passes"]==2,"Unverified")
    for name,h in proof["snapshot"].items():
        require(checksum(root/"snapshot"/name)==h,"Changed snapshot")
    for folder in (root/"pass1",root/"pass2"):
        require(checksum(folder/"summary.json")==proof["summary"],"Changed summary")
        for name,h in read(folder/"summary.json")["products"].items():
            require(checksum(folder/name)==h,"Changed output")
    return read(root/"snapshot/config.json")["files"]


def panel(image,boxes,pose,beam,scan,geom,shift,caption):
    x,y,X,Y=boxes
    size=max(96.,Y-y,X-x)*1.42
    scale=250/size
    mat=np.array([[scale,0,180-scale*(x+X)/2],[0,scale,125-scale*(y+Y)/2]])
    out=cv2.warpAffine(image,mat,(360,250))
    def uv(point):
        return tuple(np.rint(mat@np.r_[point,1]).astype(int))
    cv2.rectangle(out,uv(boxes[:2]),uv(boxes[2:]),(255,240,25),1)
    pts=pose[:,:2]*max(1,Y-y)+(boxes[:2]+boxes[2:])*.5
    for u,v in ((5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)):
        if pose[u,3] and pose[v,3]:
            cv2.line(out,uv(pts[u]),uv(pts[v]),(85,235,45),2)
    for point,mask in zip(pts,pose[:,3]):
        if mask:
            cv2.circle(out,uv(point),3,(255,160,40),-1)
    label="none"
    if beam>=0:
        xy=geom.cs[beam]*scan[beam]
        q=project(np.array([[xy[0],xy[1],0.]]),*geom.params)[0]+[0,shift]
        cv2.drawMarker(out,uv(q),(0,230,255),cv2.MARKER_CROSS,18,3)
        label=f"{scan[beam]:.2f} m"
    out=cv2.copyMakeBorder(out,32,0,0,0,cv2.BORDER_CONSTANT,value=(43,34,25))
    cv2.putText(out,caption+"  |  "+label,(8,21),cv2.FONT_HERSHEY_SIMPLEX,.47,(254,254,254),1,cv2.LINE_AA)
    return out


def report(root):
    files=verify_run(root)
    def get(key):
        p=Path(files[key]["path"])
        require(checksum(p)==files[key]["sha"],key)
        return p
    with np.load(get("windows"),allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    with np.load(root/"pass1/recovered.npz",allow_pickle=False) as z:
        new={k:z[k] for k in z.files}
    require(np.array_equal(a["window_id"],new["window_id"]),"Window order")
    with np.load(get("scans"),allow_pickle=False) as z:
        raw,valid=z["raw"],z["valid"]
    index=rows(RGB/"frames.csv")
    rgb=read(RGB/"manifest.json")
    require(checksum(RGB/"frames.csv")==rgb["index_sha256"] and checksum(RGB/"images.bin")==rgb["archive_sha256"],"Image inputs")
    geom=Geometry(read(get("meta")))
    shift=read(get("calib"))["calibration"]["deploy_shift_px"]
    sitting=[r for r in rows(root/"pass1/window_audit.csv") if r["action"]=="Sitting"]
    obs=rows(root/"pass1/sitting_observations.csv")
    extra=[r for r in obs if r["new_beam"]=="1"]
    np.random.default_rng(20261219).shuffle(extra)
    blind=root/"blind"
    blind.mkdir(exist_ok=True)
    cards,skip,lookup,summary,examples=[],[],{},[],[]
    with (RGB/"images.bin").open("rb") as f:
        def frame(i):
            r=index[i]
            f.seek(int(r["offset"]))
            return cv2.imdecode(np.frombuffer(f.read(int(r["size"])),np.uint8),1)
        for row in sitting:
            i=int(row["number"])-1
            u=np.unique(a["frame"][i],return_index=True)[1]
            for h in u:
                lookup[int(a["frame"][i,h]),int(a["track_id"][i])]=(i,h)
            if row["combined_joint"]!="1":
                continue
            mask=new["beams"][i,u,2]>=0
            distances=new["combined_lidar"][i,u,0]
            jumps=(mask[1:]&mask[:-1]&(np.abs(np.diff(distances))>.5))
            usable=np.flatnonzero(mask)
            gaps=np.diff(a["rgb_ns"][i,u][usable])<=500_000_000
            resume=int(((np.abs(np.diff(distances[usable]))>1)&gaps).sum())
            summary.append(dict(**row,native=len(u),native_accepted=int(mask.sum()),
                        jump_over_05m=int(jumps.sum()),jump_over_1m_within_500ms=resume))
            added=(new["beams"][i,:,2]>=0)&(new["beams"][i,:,0]<0)
            restored=(a["X"][i,:,:,3].sum(1)<6)&(new["X"][i,:,:,3].sum(1)>=6)
            ranks=10*added+4*restored-np.abs(np.arange(32)-15)/32
            h=int(ranks.argmax()); fid=int(a["frame"][i,h])
            im=frame(fid); scan=raw[a["scan"][i,h]]
            examples.append(np.hstack([panel(im,a["boxes"][i,h],pose,beam,scan,geom,shift,
                     f"#{i+1}  F{fid}  {name}") for name,pose,beam in (
                        ("L5",a["X"][i,h],new["beams"][i,h,0]),
                        ("Combined",new["X"][i,h],new["beams"][i,h,2]))]))
        for r in extra:
            fid,tid,j=map(int,(r["frame"],r["track_id"],r["scan"]))
            i,h=lookup[fid,tid]
            require(int(new["beams"][i,h,2])==int(r["combined"]) and a["scan"][i,h]==j,"Candidate mismatch")
            card=dict(id=len(cards)+1,frame=fid,scan=j,track_id=tid,box=a["boxes"][i,h].tolist())
            img=render(card,frame(fid),geom,raw[j],valid[j],shift)
            if img is None or int(r["combined"]) not in card["beams"].values():
                skip.append(dict(frame=fid,track_id=tid,reason="outside_view_or_crowded"))
                continue
            path=blind/f"{card['id']:02d}.jpg"
            require(cv2.imwrite(str(path),img,[cv2.IMWRITE_JPEG_QUALITY,96]),"Image write")
            card["sha256"]=checksum(path)
            cards.append(card)
    table(root/"joint_candidates.csv",summary,list(summary[0]))
    if len(examples)%2:
        examples.append(np.zeros_like(examples[0]))
    sheet=np.vstack([np.hstack(examples[i:i+2]) for i in range(0,len(examples),2)])
    require(cv2.imwrite(str(root/"examples.jpg"),sheet,[cv2.IMWRITE_JPEG_QUALITY,94]),"Panel write")
    write_json(blind/"cards.json",dict(source=checksum(root/"verification.json"),cases=cards))
    clean=[dict(id=c["id"],file=f"{c['id']:02d}.jpg",keys=list(c["beams"])) for c in cards]
    html=PAGE.replace("__CARDS__",json.dumps(clean)).replace("__HASH__",checksum(blind/"cards.json"))
    html=html.replace("semantic2d_human.csv","sitting_beams.csv").replace("run_semantic2d_lidar.py","report_semantic2d_sitting.py")
    html=html.replace("人物与雷达盲标","坐姿点簇独立复核")
    (blind/"review.html").write_text(html,encoding="utf8")
    info=dict(sitting_pairs=len(lookup),new_beams=len(extra),blind_cards=len(cards),omitted=skip,
              joint_windows=len(summary),jump_cases=[r["number"] for r in summary if r["jump_over_1m_within_500ms"]],
              mask_verified=True)
    require(len(lookup)==len(obs) and len(extra)==len(cards)+len(skip),"Inconsistent counts")
    write_json(root/"postcheck.json",info)
    print(info)


def grade(root,human):
    verify_run(root)
    manifest=root/"blind/cards.json"
    require(read(manifest)["source"]==checksum(root/"verification.json"),"Wrong source")
    candidates={(int(d["frame"]),int(d["track_id"])):int(d["combined"])
                for d in rows(root/"pass1/sitting_observations.csv") if d["new_beam"]=="1"}
    scores=Counter()
    for _,(case,label,beams) in review(human,manifest,"human").items():
        require(checksum(root/"blind"/f"{case['id']:02d}.jpg")==case["sha256"],"Image changed")
        pred=candidates[case["frame"],case["track_id"]]
        scores[classify(label,beams,pred)]+=1
    result=dict(reviewed=sum(scores.values()),counts=scores,
                precision_among_reviewed_additions=summarize(scores)["precision"],all_additions=len(candidates))
    write_json(root/("added_review_"+checksum(human)+".json"),result)
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--human",type=Path)
    args=p.parse_args()
    if args.human:
        grade(args.root,args.human)
    else:
        report(args.root)
