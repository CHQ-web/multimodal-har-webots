"""Construct contiguous real events, plus non-switch controls, on the development split."""
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from extract_transition_v2 import plan
from real_data import checksum, table, write_json, CLASSES
from safer_quality import read, require


def extract(d,event):
    # Anchor to the first sampled image whose presentation timestamp is in the target.
    i = int(np.searchsorted(d["pts"],event["start"]-1e-4))
    if i<32 or i+32>len(d["tick"]):
        return None,"insufficient_context"
    sl = slice(i-32,i+32)
    if not np.all(np.diff(d["tick"][sl])==1):
        return None,"timestamp_gap"
    if (d["pts"][i-32]<event["old_start"]-1e-4 or d["pts"][i+31]>=event["stop"]-1e-4
            or not 0<=d["tick"][i]*40-event["start"]<120):
        return None,"outside_annotation"
    if (d["count"][sl]>1).any():
        return None,"multiple_tracks"
    if (d["count"][sl]!=1).any():
        return None,"detection_gap"
    if len(set(d["tid"][sl]))!=1 or d["tid"][i]<0:
        return None,"track_break"
    x = d["x"][sl].astype("float32")
    good = x[:,:,3].sum(1)>=6
    if min(good[:32].sum(),good[32:].sum())<26 or not good[[23,27,29,31,32,34,36,40]].all():
        return None,"pose_coverage"
    box = d["box"][sl].astype("float32")
    cx = (box[:,0]+box[:,2])/2
    cy = (box[:,1]+box[:,3])/2
    m = np.stack([np.diff(cx,prepend=cx[0])/1280,np.diff(cy,prepend=cy[0])/720,
                 (box[:,2]-box[:,0])/1280,(box[:,3]-box[:,1])/720,np.ones(64)],1).astype("float32")
    return (x,m,int(d["tick"][i]),int(d["tid"][i])),"accepted"


def controls(path):
    # Three windows cover 64 ticks with two verified 16-tick overlaps.
    with np.load(path,allow_pickle=False) as file:
        d = dict(file)
    lookup = {(str(s),int(e)):i for i,(s,e) in enumerate(zip(d["scene"],d["end"]))}
    groups = defaultdict(list)
    for (scene,end),i in lookup.items():
        j,k = lookup.get((scene,end+16)),lookup.get((scene,end+32))
        if j is None or k is None:
            continue
        if not all(d[q][i]==d[q][j]==d[q][k] for q in ("subject","segment","track","y")):
            continue
        if not all((d["motion"][u,:,4]==1).all() and (d["X"][u,:,:,3].sum(1)>=6).all() for u in (i,j,k)):
            continue
        for a,b in ((i,j),(j,k)):
            require(np.array_equal(d["X"][a,16:],d["X"][b,:16]) and
                    np.allclose(d["motion"][a,17:],d["motion"][b,1:16],atol=1e-6),"Bad overlap")
        key = hashlib.sha256(f"stable-v1/{scene}/{end}".encode()).hexdigest()
        groups[str(d["subject"][i]),int(d["y"][i])].append((key,i,j,k))
    for (subject,y),choices in sorted(groups.items()):
        _,i,j,k = min(choices)
        x = np.concatenate([d["X"][i],d["X"][k]])
        m = np.concatenate([d["motion"][i],d["motion"][k]])
        m[32,:2] = d["motion"][j,16,:2]
        yield x,m,dict(kind="stable",domain=str(d["domain"][i]),scene=str(d["scene"][i]),subject=subject,
             old=y,new=y,bridge="none",tick=int(d["end"][i])+1,tid=int(d["track"][i]),offset=0,
             old_start=None,old_stop=None,start=None,stop=None,boundary=None)


def build(folder,out):
    cfg,receipt = read(folder/"plan.json"),read(folder/"receipt.json")
    require(cfg==plan() and receipt["plan"]==checksum(folder/"plan.json")
            and not receipt["test_used"],"Extraction metadata changed")
    audit,records,xs,ms = [],[],[],[]
    def append(x,m,info):
        require(x.shape==(64,17,4) and m.shape==(64,5) and np.isfinite(x).all()
                and np.isfinite(m).all() and np.all(m[:,4]==1),"Invalid sample")
        records.append(dict(event=len(records),**info,action=CLASSES[info["old"]]+"->"+CLASSES[info["new"]]))
        xs.append(x)
        ms.append(m)
    for v in cfg["scenes"]:
        path = folder/(v["scene"]+".npz")
        require(checksum(path)==receipt["files"][path.name]["sha"],"Source changed")
        with np.load(path,allow_pickle=False) as f:
            d = dict(f)
        require(np.all(np.diff(d["pts"])>=0),"Nonmonotone PTS")
        for e in v["events"]:
            data,reason = extract(d,e)
            meta = dict(kind="switch",domain="SAFER",scene=v["scene"],subject="SAFER/"+v["subject"],**e)
            audit.append(dict(**meta,status=reason))
            if data is not None:
                x,m,tick,tid = data
                append(x,m,dict(**meta,tick=tick,tid=tid,offset=tick*40-e["start"]))
    require(len(records)>0,"No continuous tracks")
    manifest = Path(cfg["manifest"])
    val = manifest.with_name("validation.npz")
    require(checksum(val)==read(manifest)["splits"]["validation"]["sha256"],"Changed controls")
    for x,m,info in controls(val):
        append(x,m,info)
    table(out/"selection.csv",audit,list(audit[0]))
    table(out/"events.csv",records,list(records[0]))
    write_json(out/"events.json",records)
    # Labels are deliberately absent from the prediction input.
    np.savez_compressed(out/"inputs.npz",X=np.stack(xs),motion=np.stack(ms))
    return records
