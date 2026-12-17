"""Integrity-checked observations and development-only labels."""
import csv
import hashlib
from pathlib import Path

import numpy as np


def read_frames(path, digest, frames, is_gt):
    source = Path(path)
    if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
        raise ValueError("Input checksum mismatch: "+source.name)
    rows = [[] for _ in range(frames)]
    with source.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            frame = int(r["frame"])
            if not 0<=frame<frames:
                raise ValueError("Frame outside sequence")
            if is_gt:
                x,y,w,h = [float(r[k]) for k in ("x","y","w","h")]
                target = r["class_name"]=="pedestrian" and r["ignore"].lower()=="false"
                entry = [x,y,x+w,y+h,float(target),float(r["visibility"])]
            else:
                entry = [float(r[k]) for k in ("x1","y1","x2","y2","confidence")]
            rows[frame].append(entry)
    result = [np.array(r,dtype=float).reshape(-1,6 if is_gt else 5) for r in rows]
    if any(not np.isfinite(a).all() or (a[:,2:4]<a[:,:2]).any() for a in result):
        raise ValueError("Invalid box")
    return result
