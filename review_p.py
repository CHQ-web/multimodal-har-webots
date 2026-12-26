"""Private visual review sheets. Keep all images and per-frame records off Git."""
import csv
import sys
from pathlib import Path
import cv2
import numpy as np
from evaluate_p import candidates,inputs,t


def review(out):
    root=out.parent
    proof=t.read(out/"verification.json")
    extraction=t.read(t.checked(root/"verification.json",proof["reference"]))
    with t.checked(out/"links.csv",proof["files"]["links.csv"]).open(encoding="utf-8-sig") as f:
        links=[r for r in csv.DictReader(f) if r["arm"]=="P4"]
    pairs=[]
    samples=[]
    rows=[]
    for j,(scene,d) in enumerate(inputs()):
        with np.load(t.checked(out/f"video{j+1}.npz",proof["files"][f"video{j+1}.npz"])) as a:
            tid=a["tid"][3]
        multi=candidates(root,extraction,j,d)
        ix=np.flatnonzero((d["count"]>1)&(d["y"]>=0))
        size={0:32,3:16}.get(j,0)
        checks=[int(v[len(v)//2]) for v in np.array_split(ix,size)] if size else []
        edges=[(int(r["start"]),int(r["end"])) for r in links if int(r["video"])==j+1]
        cap=cv2.VideoCapture(str(t.checked(scene["video"],scene["sha"])))
        frames={}
        prev=-100
        for i in sorted(set(checks+[v for pair in edges for v in pair])):
            if i-prev>40:
                cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            else:
                for _ in range(i-prev-1):
                    cap.grab()
            ok,img=cap.read()
            t.require(ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)-d["pts"][i])<1,"Wrong review frame")
            prev=i
            img=cv2.resize(img,(1280,720))
            options=multi[i] if i in multi else [(d["tid"][i],d["box"][i],d["x"][i])]
            if i in checks:
                view=img.copy()
                for k,b,x in options:
                    l,u,r,v=b.astype(int)
                    cv2.rectangle(view,(l,u),(r,v),(40,255,40) if k==tid[i] else (0,195,255),4)
                samples.append(cv2.resize(view,(384,216)))
                rows.append(dict(video=j+1,frame=i,selected=int(tid[i]),count=len(options)))
            if any(i in edge for edge in edges):
                b=next(b for k,b,x in options if k==tid[i])
                l,u,r,v=b.astype(int)
                cv2.rectangle(img,(l,u),(r,v),(0,255,90),2)
                crop=img[max(0,u-32):v+32,max(0,l-46):r+46]
                side=max(crop.shape[:2])
                square=np.zeros((side,side,3),np.uint8)
                square[:crop.shape[0],:crop.shape[1]]=crop
                frames[i]=cv2.resize(square,(156,156))
        cap.release()
        for start,end in edges:
            panel=np.zeros((187,318,3),np.uint8)
            panel[:156,:156]=frames[start]
            panel[:156,162:]=frames[end]
            cv2.putText(panel,f"V{j+1}  {start} > {end}",(8,178),0,.52,(255,255,255),1)
            pairs.append(panel)
    t.write_rows(out/"review_frames.csv",rows)
    for name,items in (("links",pairs),("sample",samples)):
        for i in range(0,len(items),16):
            sub=items[i:i+16]
            while len(sub)%4:
                sub.append(np.zeros_like(items[0]))
            sheet=np.vstack([np.hstack(sub[k:k+4]) for k in range(0,len(sub),4)])
            t.require(cv2.imwrite(str(out/f"{name}_{i//16}.jpg"),sheet),"Cannot save sheet")


if __name__=="__main__":
    review(Path(sys.argv[1]))
