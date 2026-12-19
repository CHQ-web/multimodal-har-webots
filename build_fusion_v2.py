"""Build two labeled, source-traceable, 25 Hz development sets. No model fitting."""
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np

from prepare_fusion_v2 import CACHE, HERE, BASE, read, require, checksum
from real_data import table, write_json
from causal_occlusion_recovery import make_window
from safer_quality import check_features
from ost_upfall.model import windows
from ost_fusion.model import parts

DEFAULT = BASE/"processed/safer_upfall_v2"


def weight_vector(y):
    counts=np.bincount(y,minlength=3)
    require(len(counts)==3 and counts.min()>0,"Missing training class")
    return (len(y)/(3*counts)).tolist()


def build_split(cfg,split,out,clip_rows,groups):
    batches=[]
    for d,meta in parts(cfg,split,windows,make_window):
        check_features(d["X"],d["motion"])
        if meta:
            clip_rows.append(meta)
        batches.append(d)
    arrays={k:np.concatenate([d[k] for d in batches]) for k in batches[0]}
    del batches
    y=arrays["y"]
    visible=arrays["X"][:,:,:,3]
    # Optional common coverage screen, kept separate from source-specific admission rules.
    usable=visible.sum(2)>=6
    common=usable[:,0]&usable[:,-1]&(usable.sum(1)>=26)
    common &= ~np.lib.stride_tricks.sliding_window_view(~usable,4,axis=1).all(2).any(1)
    arrays["common_pose_qc"]=common
    for domain in ("SAFER","UP-Fall","combined"):
        mask=np.ones(len(y),bool) if domain=="combined" else arrays["domain"]==domain
        for code,label in enumerate(cfg["classes"]):
            use=mask&(y==code)
            subjects,counts=np.unique(arrays["subject"][use],return_counts=True)
            groups.append(dict(split=split,domain=domain,label=label,windows=int(use.sum()),
                     share_pct=round(100*use.sum()/mask.sum(),3),subjects=len(subjects),
                     recordings=len(np.unique(arrays["recording"][use])),
                     largest_subject_pct=round(100*counts.max()/use.sum(),3),
                     missing_joint_pct=round(100*(1-visible[use].mean(dtype=float)),3),
                     common_pose_qc=int((common&use).sum())))
    path=out/(split+".npz")
    np.savez(path,**arrays)
    stats=dict(samples=len(y),by_class=np.bincount(y).tolist(),sha256=checksum(path),
               common_pose_qc=np.bincount(y[common],minlength=3).tolist(),
               subjects=len(np.unique(arrays["subject"])),scenes=len(np.unique(arrays["scene"])),
               recordings=len(np.unique(arrays["recording"])),X_shape=list(arrays["X"].shape),
               motion_shape=list(arrays["motion"].shape))
    if split=="train":
        stats["class_weights"]=weight_vector(y)
    print(split,stats,flush=True)
    return stats


def build(root):
    cfg=read(CACHE)
    require(cfg["code"]==checksum(HERE/"prepare_fusion_v2.py"),"Rerun input verification")
    out=root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    write_json(out/"sources.json",cfg)
    clips,groups=[],[]
    splits={s:build_split(cfg,s,out,clips,groups) for s in ("train","validation")}
    table(out/"alignment.csv",clips,list(clips[0]))
    table(out/"balance.csv",groups,list(groups[0]))
    files=["causal_occlusion_recovery.py","webots_pose_association.py","ost_upfall/model.py",
           "ost_fusion/model.py","build_fusion_v2.py","prepare_fusion_v2.py"]
    write_json(out/"windows.json",dict(classes=cfg["classes"],splits=splits,
               fps=25,window_frames=32,stride=dict(train=8,validation=16),
               method="SAFER original 25 Hz grid. UP-Fall nominal 60 seconds, hold previous frame.",
               upfall_timing_estimated=True,upfall_index="1-based JPEG number, -1 for SAFER",
               test_used=False,files={n:checksum(out/n) for n in ["alignment.csv","balance.csv","sources.json"]},
               code={n:checksum(HERE/n) for n in files}))
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    build(parser.parse_args().output)
