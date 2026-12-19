"""Leakage checks on sample provenance and SHA-256 fingerprints. No test features."""
import csv
import hashlib
from pathlib import Path
import numpy as np


def raw_hashes(cfg,checked,require):
    partitions=("train","validation")
    sets={p:{"video":set(),"jpeg":set(),"source_subject":set(),"source_recording":set()}
          for p in partitions}
    counts={p:0 for p in partitions}
    for source in ("safer","up"):
        for r in cfg[source].values():
            h=sets[r["split"]]
            h["source_subject"].add((source,r["subject"]))
            h["source_recording"].add((source,r["recording"]))
            if source=="safer":
                h["video"].add(r["sha256"])
    folders={k.replace("_","/"):r["split"] for k,r in cfg["up"].items()}
    with checked(Path(cfg["jpeg_index"]),cfg["index_hash"]).open(encoding="ascii") as f:
        for path,sha,_ in csv.reader(f,delimiter="\t"):
            key=folders.get(path.rsplit("/",1)[0])
            if key:
                sets[key]["jpeg"].add(sha)
                counts[key]+=1
    require(counts=={"train":214162,"validation":53182},"Wrong raw input count")
    return sets


def fingerprints(d,require):
    n=len(d["y"])
    x,m=d["X"],d["motion"]
    require(x.shape==(n,32,17,4) and m.shape==(n,32,5) and x.dtype==m.dtype==np.float32
            and d["y"].dtype==np.int64 and set(d["y"])=={0,1,2},"Invalid features")
    require(np.isfinite(x).all() and np.isfinite(m).all() and (x[...,3]==(x[...,2]>=.30)).all()
            and (x[...,3]<=m[:,:,4,None]).all() and not m[:,0,:2].any(),"Invalid masks")
    keys={(str(scene),int(end)) for scene,end in zip(d["scene"],d["end"])}
    require(len(keys)==n,"Repeated source window")
    hashes={"subject":set(d["subject"]),"recording":set(d["recording"]),"scene":set(d["scene"]),
            "window":keys,"skeleton":set(),"skeleton_motion":set()}
    for a,b in zip(x,m):
        h=hashlib.sha256(a.tobytes())
        hashes["skeleton"].add(h.digest())
        h.update(b.tobytes())
        hashes["skeleton_motion"].add(h.digest())
    return hashes


def intersections(a,b):
    if set(a)!=set(b):
        raise ValueError("Partition checks differ")
    return {k:len(a[k]&b[k]) for k in a}
