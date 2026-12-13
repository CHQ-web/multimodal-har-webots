"""Index JRDB development ROS1 laser scans against native camera times. No label fitting."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from real_data import BASE, checksum, safe_child, write_json


def causal_pairs(frame_s, scan_s, tolerance_ms):
    frames, scans = (np.asarray(x, dtype=np.float64) for x in (frame_s, scan_s))
    for values in (frames, scans):
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (np.diff(values)<0).any():
            raise ValueError("Expected nonempty ordered timestamps in seconds")
    if not np.isfinite(tolerance_ms) or tolerance_ms <= 0:
        raise ValueError("Invalid tolerance")
    idx = np.searchsorted(scans, frames, side="right") - 1
    delta = (frames-scans[np.maximum(idx,0)])*1000
    valid = (idx>=0) & (delta<=tolerance_ms+1e-3)
    return np.where(valid,idx,-1),np.where(valid,delta,np.nan)


def read_bag(path):
    from rosbags.highlevel import AnyReader
    stamps, scans = [], []
    geometry = None
    with AnyReader([path]) as bag:
        connections = [c for c in bag.connections if c.topic.lstrip("/")=="segway/scan_multi"
                       and c.msgtype=="sensor_msgs/msg/LaserScan"]
        if len(connections)!=1:
            raise ValueError("Need exactly one segway/scan_multi LaserScan stream")
        for conn, stamp, raw in bag.messages(connections=connections):
            msg = bag.deserialize(raw,conn.msgtype)
            g = (len(msg.ranges),msg.angle_min,msg.angle_increment,msg.range_min,msg.range_max)
            if not g[0] or not np.isfinite(g).all() or not g[2] or g[4]<=g[3]:
                raise ValueError("Invalid scan geometry")
            if geometry is not None and geometry!=g:
                raise ValueError("Scan geometry changed")
            geometry=g
            stamps.append(stamp / 1e9)  # bag time, same convention as RWTH JRDB preprocessing
            scans.append(msg.ranges.copy())
    if not scans:
        raise ValueError("Empty scan stream")
    return np.array(stamps),np.stack(scans),geometry


def prepare(base, seq, tolerance_ms):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",seq):
        raise ValueError("Expected a sequence name")
    root=base/"datasets/JRDB/development"
    bag=safe_child(root,f"rosbags/{seq}.bag")
    frame_file=safe_child(root,f"timestamps/{seq}/frames_img.json")
    out=base/"processed/jrdb"/seq
    frames=json.loads(frame_file.read_text(encoding="utf8"))["data"]
    ft=np.array([float(r["timestamp"]) for r in frames])
    frame_ids=np.asarray([str(r["frame_id"]) for r in frames])
    if len(set(frame_ids))!=len(frames):
        raise ValueError("Duplicate frame IDs")
    ts,raw,geom=read_bag(bag)
    idx,dt=causal_pairs(ft,ts,tolerance_ms)
    if not (idx>=0).any():
        raise ValueError("No matches. Check sequence, timestamp units and clock origin.")
    valid=np.isfinite(raw)&(raw>=geom[3])&(raw<=geom[4])&(raw>0)
    out.mkdir(exist_ok=True,parents=True)
    dst=out/"scans.npz"
    temp=out/"scans.tmp.npz"
    np.savez_compressed(temp,frame_id=frame_ids,frame_s=ft,scan_s=ts,scan_idx=idx,age_ms=dt,
                        ranges=raw,valid=valid,angle_min=geom[1],angle_increment=geom[2],
                        range_min=geom[3],range_max=geom[4])
    temp.replace(dst)
    report=dict(sequence=seq,role="external_development_only",camera_frames=len(frames),
                scans=len(ts),beams=int(geom[0]),missing_scan_frames=int((idx<0).sum()),
                tolerance_ms=tolerance_ms,p95_age_ms=float(np.nanpercentile(dt,95)),
                invalid_return_fraction=float(1-valid.mean()),calibration_verified=False,
                bag_sha256=checksum(bag),timeline_sha256=checksum(frame_file),sha256=checksum(dst))
    write_json(out/"alignment.json",report)
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sequence")
    p.add_argument("--root",type=Path,default=BASE)
    p.add_argument("--max-age-ms",type=float, default=50.)
    args=p.parse_args()
    prepare(args.root,args.sequence,args.max_age_ms)
