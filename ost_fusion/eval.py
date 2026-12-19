"""Reconstruct both development splits and compare every exported example."""
import argparse
import json
from pathlib import Path
import numpy as np
from model import require, parts, checked
from data import raw_hashes, fingerprints, intersections
from screening import windows
from causal_occlusion_recovery import make_window


def verify_split(folder,cfg,meta,split):
    info=meta["splits"][split]
    file=checked(folder/f"{split}.npz",info["sha256"])
    with np.load(file,allow_pickle=False) as f:
        d=dict(f)
    lo=0
    for chunk,_ in parts(cfg,split,windows,make_window):
        hi=lo+len(chunk["y"])
        for k,v in chunk.items():
            require(np.array_equal(d[k][lo:hi],v),"Replay mismatch "+split+" "+k)
        lo=hi
    y=d["y"]
    counts=np.bincount(y,minlength=3)
    require(len(y)==lo==info["samples"] and counts.tolist()==info["by_class"],"Wrong class counts")
    if split=="train":
        require(np.allclose(info["class_weights"],len(y)/(3*counts)),"Incorrect class weights")
    flags=(d["X"][...,3].sum(2)>=6)
    common=(flags[:,0]&flags[:,-1]&(flags.sum(1)>=26)&
            ~np.lib.stride_tricks.sliding_window_view(~flags,4,axis=1).all(2).any(1))
    require(np.array_equal(d["common_pose_qc"],common),"Coverage flag mismatch")
    use=d["domain"]=="UP-Fall"
    ids=d["upfall_jpeg_index"][use]
    duration=np.array([cfg["up"][s]["frames"] for s in d["scene"][use]])[:,None]
    ticks=d["end"][use,None]-31+np.arange(32)
    # Independent check of t_source <= t_grid < t_next using integer arithmetic.
    lag=ticks*duration-(ids-1)*1500
    require((lag>=0).all() and (lag<1500).all() and np.all(ids>=1)
            and (ticks*duration<=(duration-1)*1500).all() and common[use].all()
            and (d["upfall_jpeg_index"][~use]==-1).all(),"Clock alignment failed")
    hashes=fingerprints(d,require)
    sources={}
    for domain in ("SAFER","UP-Fall"):
        mask=d["domain"]==domain
        sources[domain]=dict(n=int(mask.sum()),by_class=np.bincount(y[mask],minlength=3).tolist(),
                             subjects=len(set(d["subject"][mask])))
    summary=dict(samples=lo,counts=counts.tolist(),fractions=(counts/lo).tolist(),
                 imbalance=float(counts.max()/counts.min()),source=sources,
                 common=int(common.sum()),duplicates_within=lo-len(hashes["skeleton_motion"]),
                 repeated_upfall_steps=int((np.diff(ids,axis=1)==0).sum()),
                 mean_distinct_upfall_frames=float(1+(np.diff(ids,axis=1)>0).sum(1).mean()))
    return hashes,summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["full"],required=True)
    parser.add_argument("--split",choices=["validation"],required=True)
    parser.parse_args()
    pointer=json.loads(Path("config.json").read_text(encoding="utf8"))
    root=Path(pointer["folder"])
    meta=json.loads(checked(root/"windows.json",pointer["manifest"]).read_text(encoding="utf8"))
    for k,digest in meta["files"].items():
        checked(root/k,digest)
    cfg=json.loads((root/"sources.json").read_text(encoding="utf8"))
    require(meta["test_used"] is False and cfg["classes"]==meta["classes"]==["Walking","Standing","Sitting"]
            and meta["fps"]==25 and meta["window_frames"]==32,"Invalid configuration")
    sets=raw_hashes(cfg,checked,require)
    summaries={}
    for split in ("train","validation"):
        features,summary=verify_split(root,cfg,meta,split)
        sets[split].update(features)
        summaries[split]=summary
    overlap=intersections(sets["train"],sets["validation"])
    print(json.dumps(dict(leakage_checks_failed=sum(v>0 for v in overlap.values()),
                          overlap=overlap,splits=summaries),allow_nan=False))


if __name__=="__main__":
    main()
