"""Build local target overlays for inspection and a table of accepted native-frame spans."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from real_data import table,checksum
from upfall_pose import REPO, read


def draw(row,a,i,index):
    img=cv2.imread(str(REPO/row["clip"].replace("_","/")/f"frame_{i+1:04d}.jpg"))
    tid=a["track_id"][i]
    color=(60,255,40) if a["good"][i] else (0,180,255)
    if tid>=0:
        x,y,u,v=np.rint(a["box"][i]).astype(int)
        cv2.rectangle(img,(x,y),(u,v),color,2)
        for p in a["xy"][i,a["mask"][i]]:
            cv2.circle(img,tuple(np.rint(p).astype(int)),2,(25,235,255),-1)
    img=cv2.resize(img,(146,146),interpolation=cv2.INTER_AREA)
    img=cv2.copyMakeBorder(img,18,0,0,0,cv2.BORDER_CONSTANT)
    cv2.putText(img,f"{index} {row['label'][0]} C{row['camera'][-1]} id{tid}",(2,13),
                cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
    return img


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    run=p.parse_args().run
    receipt=read(run/"verification.json")
    if receipt["status"]!="PASS" or receipt["files"]["clips.csv"]!=checksum(run/"clips.csv"):
        raise ValueError("Unverified scores")
    with (run/"clips.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    sheets={"val_mid":[],"walk_edge":[],"walk_break":[]}
    review=[]
    windows=[]
    for r in rows:
        path=run/"filtered"/r["split"]/(r["clip"]+".npz")
        if checksum(path)!=r["sha256"]:
            raise ValueError("Modified export")
        with np.load(path,allow_pickle=False) as f:
            a=dict(f)
        n=len(a["good"])
        if (n!=int(r["frames"]) or int(a["good"].sum())!=int(r["target_good"])
            or not np.array_equal(a["mask"],a["scores"]>=.3)
            or a["xy"].shape!=(n,17,2) or np.any(a["xy"][~a["mask"]])):
            raise ValueError("Export structure mismatch")
        for start in a["window_start"][a["window_code"]==0]:
            span=slice(start,start+32)
            active=a["segment"][span]
            g=a["good"][span]
            if (len(set(active[active>=0]))!=1 or not g[0] or not g[-1] or g.sum()<26
                or "0000" in "".join(g.astype(int).astype(str))
                or len(set(a["track_id"][span][active>=0]))!=1):
                raise ValueError("Window check failed")
            windows.append(dict(split=r["split"],clip=r["clip"],label=r["label"],start=start,
                                end=start+31,track_id=a["track_id"][start],
                                segment=a["segment"][start],good_frames=g.sum()))
        picks={}
        if r["split"]=="validation":
            picks["val_mid"]=n//2
        if r["label"]=="Walking":
            if r["camera"]=="Camera2":
                picks["walk_edge"]=int(np.argmax((a["box"][:,0]+a["box"][:,2])*a["good"]))
            else:
                good=np.flatnonzero(a["good"])
                if len(good)>1:
                    picks["walk_break"]=int(good[1+np.argmax(np.diff(good))])
        for key,i in picks.items():
            index=len(sheets[key])+1
            sheets[key].append(draw(r,a,i,index))
            review.append(dict(sheet=key,index=index,clip=r["clip"],frame=i,
                               track_id=a["track_id"][i],good=int(a["good"][i])))
    for key,imgs in sheets.items():
        imgs.extend([np.zeros_like(imgs[0])]*(-len(imgs)%8))
        grid=np.vstack([np.hstack(imgs[i:i+8]) for i in range(0,len(imgs),8)])
        if not cv2.imwrite(str(run/(key+".jpg")),grid):
            raise OSError("Cannot save review sheet")
    table(run/"review.csv",review,list(review[0]))
    table(run/"native_windows.csv",windows,list(windows[0]))
    print("Checked",len(windows),"windows. Review frames:",len(review))


if __name__=="__main__":
    main()
