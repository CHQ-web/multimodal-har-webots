"""Build prediction-free cards for person-to-scan review. Local data only."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from real_data import BASE, checksum, write_json
from safer_quality import read, require
from ost_semantic2d.model import Geometry, project
from report_semantic2d_fusion import verify

OLD = BASE/"results/semantic2d_association_v2/20261219_000906_577158"
ROOT = BASE/"results/semantic2d_reliability_v1"
COLORS = [(0,230,255),(252,195,35),(242,85,244),(80,235,75),(30,116,255),(215,255,125)]


def sample(path):
    groups = {k: [] for k in ("clear", "overlap", "weak", "mixed")}
    with path.open(encoding="utf8") as file:
        for line in file:
            v = json.loads(line)
            f = v["frame"]
            if f < 15 or abs(f-361)<25 or abs(f-12235)<25:
                continue
            for p in v["tracks"]:
                x,y,X,Y = p["box"]
                h = Y-y
                if h < 48 or x<3 or X>637 or Y>356:
                    continue
                overlap = 0
                for q in v["tracks"]:
                    if q is p:
                        continue
                    l,t,r,b = q["box"]
                    overlap = max(overlap,max(0,min(X,r)-max(x,l))*max(0,min(Y,b)-max(y,t))/((X-x)*h))
                k = ("overlap" if overlap>.12 else "weak" if sum(p["mask"])<6 else
                     "clear" if h>135 and sum(p["mask"])>=12 else "mixed")
                groups[k].append((f, v["scan_index"], p["track_id"], p["box"], k))
    rng = np.random.default_rng(20261219)
    items = []
    for k in ("overlap","weak","clear","mixed"):
        rng.shuffle(groups[k])
        for item in groups[k]:
            if all(abs(a[0]-item[0])>=20 and a[2]!=item[2] for a in items):
                items.append(item)
            if sum(a[-1]==k for a in items)==12:
                break
    rng.shuffle(items)
    return items


def txt(im, s, x, y, color=(248,248,248), size=.49):
    for c,w in [((15,15,15),3),(color,1)]:
        cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,c,w,cv2.LINE_AA)


def render(case, im, g, raw, valid, shift):
    x,y,X,Y = case["box"]
    cx = (x+X)/2
    rad = max((X-x)*.90, 49, (Y-y)*.55)
    scale = 148/rad
    def coord(u,v):
        return round(148+(u-cx)*scale),round(176+(v-Y)*scale)
    matrix = np.array([[scale,0,148-cx*scale],[0,scale,176-Y*scale]])
    crop = cv2.warpAffine(im,matrix,(296,222))
    panel = np.full((300,600,3),(36,29,22),np.uint8)
    ctx = im.copy()
    cv2.rectangle(ctx,(round(x),round(y)),(round(X),round(Y)),(255,245,45),2)
    left = cv2.resize(ctx,(296,166),interpolation=cv2.INTER_AREA)
    panel[28:194,:296] = left
    pts = g.clusters(raw,valid)
    candidates = []
    for seg in sorted(pts,key=lambda a:a[6]):
        a,b,k,d,_,_,u,v,_,_ = seg
        px,py = coord(u,v+shift)
        if not (0<=px<296 and 0<=py<222):
            continue
        candidates.append((int(a),int(b),int(k),float(d),px,py))
    if len(candidates)>12:
        return None
    ks = np.flatnonzero(valid & (raw>=.5) & (raw<=12))
    uv = project(np.column_stack((g.cs[ks]*raw[ks,None], np.zeros(len(ks)))),*g.params)
    projected = {}
    for beam,(u,v) in zip(ks,uv):
        if np.isfinite(u+v):
            point = coord(u,v+shift)
            projected[beam] = point
            cv2.circle(crop,point,1,(215,215,215),-1)
    used = []
    for index,(a,b,k,d,px,py) in enumerate(candidates):
        c = COLORS[index%len(COLORS)]
        name = chr(65+index)
        for m in range(a,b+1):
            if m in projected:
                cv2.circle(crop,projected[m],2,c,-1)
        tx = min(277,max(3,px-6))
        ty = next((py+dy for dy in (-12,26,-32,45,-52,65,-72,85) if 15<=py+dy<=215
                   and all(abs(tx-xx)>16 or abs(py+dy-yy)>17 for xx,yy in used)),max(15,py-12))
        used.append((tx,ty))
        cv2.line(crop,(px,py),(tx+5,ty-6),c,1)
        txt(crop,name,tx,ty,c,.56)
        txt(panel,f"{name} {d:.2f}m",4+98*(index%3),215+21*(index//3),c,.44)
    panel[28:250,302:598] = crop
    txt(panel,f"#{case['id']:02d}    Frame {case['frame']}    Box {case['track_id']}",6,19)
    txt(panel,"Raw scan / segmented returns",308,19)
    txt(panel,"Target center at vertical marks",310,276,size=.45)
    for v in (28,241):
        cv2.line(panel,(450,v),(450,v+8),(255,245,45),2)
    case["beams"] = {chr(65+i):k for i,(_,_,k,*_) in enumerate(candidates)}
    return panel


def build():
    paths, summary = verify(OLD)
    rgb = BASE/"processed/semantic2d_rgb_v1"
    manifest = read(rgb/"manifest.json")
    require(checksum(rgb/"images.bin")==manifest["archive_sha256"] and
            checksum(rgb/"frames.csv")==manifest["index_sha256"],"RGB changed")
    with (rgb/"frames.csv").open() as f:
        frames = list(csv.DictReader(f))
    with np.load(paths["scans"],allow_pickle=False) as z:
        raw,valid = z["raw"],z["valid"]
    g = Geometry(read(paths["model"]))
    folder = ROOT/"blind"
    folder.mkdir(parents=True,exist_ok=False)
    cases,images = [],[]
    with (rgb/"images.bin").open("rb") as archive:
        for i,j,tid,box,group in sample(paths["poses"]):
            row = frames[i]
            require(j==int(row["scan_index"]) and i==int(row["frame"]),"Bad index")
            archive.seek(int(row["offset"]))
            im = cv2.imdecode(np.frombuffer(archive.read(int(row["size"])),np.uint8),1)
            case = dict(id=len(cases)+1,frame=i,scan=j,track_id=tid,box=box,stratum=group)
            panel = render(case,im,g,raw[j],valid[j],summary["calibration"]["deploy_shift_px"])
            if panel is None:
                continue
            img = folder/f"{case['id']:02d}.jpg"
            require(cv2.imwrite(str(img),panel,[cv2.IMWRITE_JPEG_QUALITY,96]),"image write")
            case["sha256"] = checksum(img)
            cases.append(case)
            images.append(panel)
    for i in range(0,len(images),8):
        tiles = images[i:i+8]
        tiles += [np.zeros_like(images[0])]*(8-len(tiles))
        grid = np.vstack([np.hstack(tiles[k:k+2]) for k in range(0,8,2)])
        require(cv2.imwrite(str(folder/f"sheet{i//8+1}.jpg"),grid,[cv2.IMWRITE_JPEG_QUALITY,96]),"grid")
    write_json(folder/"cards.json",dict(source=checksum(OLD/"verification.json"),cases=cases))
    print(len(cases),checksum(folder/"cards.json"),folder)


if __name__=="__main__":
    build()
