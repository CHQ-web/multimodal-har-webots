"""Label-blind CUDA re-detection. Keep all candidates for deterministic replay."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np

from real_data import BASE,checksum,write_json
from safer_quality import read,require
from run_semantic2d_windows import verify,RGB,PREVIOUS

WINDOWS = BASE/"processed/semantic2d_windows_v1/run_20261219_004217_231455"
ROOT = BASE/"results/semantic2d_sitting_v1"
ASSOC = BASE/"results/semantic2d_association_v2/20261219_000906_577158"
REVIEW = "d079632059b9f2e7020bf8b149df71602771d69bb7954ecb2d0940ee14a30829"
CACHE = ROOT/"context_v1"


def region(box):
    x,y,X,Y=box
    w,h=X-x,Y-y
    if w<14 or h<24:
        return None
    # Preserve scene context below a potentially truncated lower edge.
    pad=max(.35*w,.17*h)
    return max(0,int(x-pad)),max(0,int(y-.22*h)),min(640,int(X+pad+1)),min(360,int(Y+.42*h+1))


def collect():
    verify(WINDOWS)
    meta=read(WINDOWS/"snapshot/config.json")
    for v in meta["files"].values():
        require(checksum(Path(v["path"]))==v["sha"],"Source changed")
    require(checksum(RGB/"images.bin")==meta["archive_sha256"],"RGB drift")
    c=read(PREVIOUS/"snapshot/config.json")["files"]["cards"]
    require(checksum(Path(c["path"]))==c["sha"],"Card keys changed")
    with np.load(WINDOWS/"pass1/windows.npz",allow_pickle=False) as z:
        keys=set(zip(z["frame"].ravel().tolist(),np.repeat(z["track_id"],32).tolist()))
    keys.update((r["frame"],r["track_id"]) for r in read(Path(c["path"]))["cases"])
    with (RGB/"frames.csv").open(encoding="utf-8-sig") as f:
        index=list(csv.DictReader(f))
    todo=[]
    with Path(meta["files"]["poses"]["path"]).open(encoding="utf8") as f:
        for frame,line in enumerate(f):
            for p in json.loads(line)["tracks"]:
                if (frame,p["track_id"]) in keys and sum(p["mask"])<6:
                    box=region(p["box"])
                    if box:
                        todo.append((frame,p["track_id"],box))
    print("Target pairs",len(keys),"context crops",len(todo),flush=True)
    from prepare_safer_windows import CudaPose
    detector=CudaPose()
    detector.body.pose_model.score_thr=.50
    sha=checksum(Path(detector.body.pose_model.session._model_path))
    require(sha==read(BASE/"results/semantic2d_crop_ablation_v1/runtime.json")["sha256"],"Different RTMO")
    CACHE.mkdir(parents=True,exist_ok=True)
    config=dict(version=checksum(Path(__file__)),weights=sha,runtime=detector.info,keys=len(keys),crops=len(todo),
                rgb=meta["archive_sha256"],windows=checksum(WINDOWS/"pass1/windows.npz"),cards=c["sha"],
                poses=meta["files"]["poses"]["sha"],score=.5)
    if (CACHE/"config.json").is_file():
        require(config==read(CACHE/"config.json"),"Incompatible cache")
    write_json(CACHE/"config.json",config)
    hashes={}
    with (RGB/"images.bin").open("rb") as stream:
        last=-1
        for start in range(0,len(todo),200):
            path=CACHE/f"block_{start:05d}.json"
            if not path.exists():
                out=[]
                for frame,tid,(x,y,X,Y) in todo[start:start+200]:
                    if frame!=last:
                        row=index[frame]
                        stream.seek(int(row["offset"]))
                        im=cv2.imdecode(np.frombuffer(stream.read(int(row["size"])),np.uint8),1)
                        require(im.shape==(360,640,3),"Bad image")
                        last=frame
                    pts,scores=detector.body(im[y:Y,x:X].copy())
                    pts=np.asarray(pts).reshape(-1,17,2)+np.array([x,y])
                    scores=np.asarray(scores).reshape(-1,17)
                    scores=np.where(np.isfinite(pts).all(2)&np.isfinite(scores),scores,0.)
                    pts[~np.isfinite(pts)]=0
                    out.append(dict(frame=frame,track_id=tid,xy=pts.tolist(),scores=scores.tolist()))
                write_json(path,out)
            require([(r["frame"],r["track_id"]) for r in read(path)]==
                    [(f,i) for f,i,_ in todo[start:start+200]],"Partial block")
            hashes[path.name]=checksum(path)
            print("Cached",min(start+200,len(todo)),"/",len(todo),flush=True)
    write_json(CACHE/"receipt.json",dict(config=checksum(CACHE/"config.json"),blocks=hashes))


if __name__=="__main__":
    collect()
