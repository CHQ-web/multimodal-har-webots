"""Track-conditioned P4/N5 replay on reviewed, synchronized Semantic2D windows."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import torch
from continuous_safer import weights,predictor,predict,phase_features,score,t
from rise_stability import run
from p_continuity import select,route,windows
from load_semantic2d_joint import ROOT,load_joint
from ost_semantic_windows.model import features
from ost_floor_furniture.model import Background
from semantic2d_calibration import transform_to_root

BASE=ROOT/"run_20261219_215820_526005"
REVIEW=BASE/"reviewed_d5d4bda80c64af06"
SPLITS=("train","validation","floor_reviewed")


def dataset():
    audit=t.read(REVIEW/"audit.json")
    leak=t.read(t.checked(REVIEW/"leakage.json",audit["products"]["leakage.json"]))
    t.require(audit["development_only"] and not leak["test_used"] and not any(leak["intersections"].values()),"Leakage")
    parts=[]
    for split in SPLITS:
        name=split+".npz"
        with np.load(t.checked(REVIEW/name,audit["products"][name])) as f:
            t.require(list(f["groups"])==["L8","L11-D"] and list(f["classes"])==["Walking","Standing","Sitting"],"Order")
            a={k:f[k] for k in f.files if k not in ("classes","groups","lidar_fields")}
        if split!="floor_reviewed":
            ref=load_joint("M6",split,task=BASE)
            for k in ("X","motion","window_id","y"):
                t.require(np.array_equal(ref[k],a[k]),"Changed lobby split")
        a["split"]=np.repeat(split,len(a["y"]))
        parts.append(a)
    d={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    t.require(d["pose_qc"].all() and np.isin(d["y"],range(3)).all() and
              np.array_equal(d["paired"],(d["lidar_mask"].sum(1)>=16).all(1)),"QC mismatch")
    return d


def sources():
    receipt=t.read(BASE/"verification.json")
    t.require(receipt["status"]=="PASS" and receipt["development_only"] and receipt["engine"]==t.REV,"Source")
    cfg=t.read(t.checked(BASE/"snapshot/config.json",receipt["snapshot"]["config.json"]))
    for scene in cfg["scenes"]:
        f={k:t.checked(v["path"],v["sha"]) for k,v in scene["files"].items() if k in ("scans","sensors","pose")}
        meta=t.read(f["sensors"])
        s=meta["scan"]
        tf,path=transform_to_root(meta["tf_static"],s["frame"])
        t.require(path[-1]=="base_link" and scene["name"]==meta["sequence"],"Calibration")
        theta=s["angle_min"]+np.arange(s["beams"])*s["angle_increment"]
        cs=np.column_stack([np.cos(theta),np.sin(theta)])
        odom=Path(f["sensors"]).with_name("odom.npz")
        with np.load(odom) as z,np.load(f["scans"]) as a:
            bg=Background(a["raw"],a["valid"],a["stamp_ns"],a["arrival_ns"],cs,tf,z["times"],z["values"])
        yield scene["code"],Path(f["pose"]),bg,t.checksum(odom)


def prepare(d):
    world=np.zeros_like(d["lidar"][...,:2],dtype=float)
    stamps=np.zeros_like(d["scan"])
    good=np.zeros_like(d["scan"],dtype=bool)
    rivals={}
    odom={}
    for code,path,bg,sha in sources():
        odom[code]=sha
        ids=np.flatnonzero(d["scene"]==code)
        wanted=set(d["frame"][ids].flatten())
        with path.open(encoding="utf8") as f:
            for fr in map(json.loads,f):
                if fr["frame"] not in wanted:
                    continue
                pp=fr["tracks"]
                boxes=np.asarray([p["box"] for p in pp],float)
                x=features(boxes,*[np.asarray([p[k] for p in pp]) for k in ("keypoints","scores")],
                           np.asarray([p["mask"] for p in pp],bool))
                rivals[code,fr["frame"]]=[(p["track_id"],b.astype(np.float32)*2,pose)
                                           for p,b,pose in zip(pp,boxes,x)]
        scan=d["scan"][ids]
        good[ids]=(scan>=0)&bg.ok[scan]
        stamps[ids]=bg.st[scan]
        for q in (0,1):
            mask=d["lidar_mask"][ids,:,q]
            j=scan[mask]
            k=d["beam"][ids,:,q][mask]
            xy=d["lidar"][ids,:,q,1:3][mask]
            t.require((j>=0).all() and bg.valid[j,k].all() and np.allclose(xy,bg.cs[k]*bg.raw[j,k,None],atol=1e-5),"Wrong beam")
            w=world[ids,:,q]
            w[mask]=np.einsum("nij,nj->ni",bg.rot[j],xy)+bg.offset[j]
            world[ids,:,q]=w
    return rivals,world,stamps,good,odom


def sequences(d):
    groups=defaultdict(list)
    for i in range(len(d["scene"])):
        groups[(d["split"][i],d["scene"][i],d["track_id"][i])].append(i)
    for group in groups.values():
        order=sorted(group,key=lambda i:d["grid_ns"][i,0])
        for ids in np.split(order,np.flatnonzero(np.diff(d["grid_ns"][order,0])!=1280000000)+1):
            yield ids


def target(d,ids,rivals):
    # Each window has a named target. Never borrow a bystander's pose or beam.
    i=ids[0]
    code,tid=d["scene"][i],d["track_id"][i]
    x=d["X"][ids].reshape(-1,17,4)
    box=d["boxes"][ids].reshape(-1,4)*2
    frame=d["frame"][ids].flatten()
    take=np.zeros(len(frame),bool)
    last=None
    previous=-100
    for k,f in enumerate(frame):
        people=rivals[code,f]
        anchor=next(p for p in people if p[0]==tid)
        t.require(np.array_equal(anchor[1],box[k]) and np.array_equal(anchor[2],x[k]),"Pose alignment")
        chosen=anchor if not k else select(people,last,k-previous)
        if chosen is not None and chosen[0]==tid:
            take[k]=True
            last=anchor
            previous=k
    r=route(dict(tick=frame,count=take.astype(int),tid=np.full(len(frame),tid),box=box,x=x),{},"P4")
    return r,take


@torch.no_grad()
def visual(d,rivals):
    torch.set_float32_matmul_precision("high")
    models,m4,heads,phase=weights()
    seeds=[c["training_seed"] for c in models]
    n=len(d["scene"])
    outputs=np.full((len(seeds),n),-1,int)
    accepted=np.zeros_like(d["source_new"],bool)
    pieces=[]
    for ids in sequences(d):
        r,take=target(d,ids,rivals)
        accepted[ids]=take.reshape(-1,32)
        ends,z,b=windows(r)
        if len(ends):
            pieces.append((ids,ends,z,b,r["segment"][ends]))
    z=np.concatenate([a[2] for a in pieces])
    b=np.concatenate([a[3] for a in pieces])
    u,v=torch.from_numpy(z).cuda(),torch.from_numpy(b).cuda()
    v[...,2:4]=0
    logits=np.stack([predictor(c)(u,v) for c in models])
    raw,diag=predict(z,b,logits,m4,heads)
    h=score(phase_features(z,b),phase)
    t.require(np.isfinite(logits).all() and np.isfinite(h).all(),"Invalid scores")
    offset=0
    for ids,ends,_,_,segments in pieces:
        for ix in np.split(np.arange(len(ends)),np.flatnonzero(np.diff(segments))+1):
            loc=ix+offset
            final=ends[ix]%32==31
            for j in range(len(seeds)):
                p=run(raw[1,j,loc],raw[2,j,loc],diag[:,loc].T,h[loc],"N5")
                outputs[j,ids[ends[ix][final]//32]]=p[final]
        offset+=len(ends)
    t.require(np.all((outputs>=0)==(outputs[0]>=0)),"Coverage drift")
    return seeds,outputs,accepted
