"""Frozen evaluation. The runner receives features, never action or subject labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from data import checked
from reference_loader import load


def mirror(x,m):
    z=x[:,:,[0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15]].copy()
    z[:,:,:,0]*=-1
    v=m.copy()
    v[:,:,0]*=-1
    return z,v


def cases(x,m,u,b,native,slow,validation,vm):
    yield "original",x,m
    yield "tracked_pose_only",u,m
    yield "tracked_motion_only",x,b
    yield "tracked_both",u,b
    for title,indices in [("w",[2]),("h",[3]),("wh",[2,3]),("velocity",[0,1])]:
        tmp=m.copy()
        tmp[:,:,indices]=b[:,:,indices]
        yield "tracked_"+title,x,tmp
    tmp=m.copy()
    tmp[:,:,:2]=0
    yield "zero_velocity",x,tmp
    yield "no_pose",np.zeros_like(x),m
    yield "no_motion",x,np.zeros_like(m)
    # Probe the same relative changes in width and height. Keep normalized pose fixed.
    for pct in (80,90,110,120):
        for title,indices in [("w",[2]),("h",[3]),("scale",[2,3])]:
            tmp=m.copy()
            tmp[:,:,indices]*=pct/100
            yield f"{title}_{pct}",x,tmp
    yield "mirror",*mirror(x,m)
    # Negative controls on real Standing and other validation classes.
    yield "validation_original",validation,vm
    yield "validation_mirror",*mirror(validation,vm)
    for title,col,pct in [("w",2,80),("w",2,120),("h",3,90),("h",3,110)]:
        tmp=vm.copy()
        tmp[:,:,col]*=pct/100
        yield f"validation_{title}_{pct}",validation,tmp
    # Alternative time grids: linear interpolation of observed positions only; and native 15 fps.
    yield "interpolated_25",native[0],native[1]
    yield "native_15",slow[0],slow[1]


@torch.inference_mode()
def run(cfg):
    torch.set_num_threads(2)
    with np.load(checked(cfg["input"],cfg["sha"]),allow_pickle=False) as a:
        if set(a.files)!=set("x m u b linear lm slow sm val vm".split()):
            raise ValueError("Unexpected input keys")
        conditions=cases(a["x"],a["m"],a["u"],a["b"],(a["linear"],a["lm"]),
                          (a["slow"],a["sm"]),a["val"],a["vm"])
    nets={k:load(checked(v["weights"],v["weight_sha"]),v,cfg["classes"]).eval()
          for k,v in cfg["models"].items()}
    out={}
    for name,x,m in conditions:
        if x.shape!=(len(x),32,17,4) or m.shape!=(len(x),32,5) or len(x) not in (112,5157):
            raise ValueError("Wrong features")
        tx,tm=torch.from_numpy(x),torch.from_numpy(m)
        out[name]={}
        for arm,net in nets.items():
            if name.startswith("validation_") and arm not in ("A","F"):continue
            scores=torch.cat([net(s,t) for s,t in zip(tx.split(128),tm.split(128),strict=True)])
            if not torch.isfinite(scores).all():raise ValueError(name)
            out[name][arm]=scores.argmax(1).tolist()
    return dict(conditions=out,feature_sha=cfg["sha"],windows=len(out["original"]["F"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["full"],required=True)
    p.add_argument("--split",choices=["validation"],required=True)
    p.parse_args()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    print(json.dumps(run(json.loads(Path("config.json").read_text(encoding="utf8")))))
