"""Combine labeled examples along the sample axis. All end indices use a 25 Hz grid."""
import hashlib
from pathlib import Path

import numpy as np


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def checked(path,sha):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1048576),b""):
            h.update(block)
    require(h.hexdigest()==sha,path.name+" checksum")
    return path


def native_grid(n):
    # n frames per nominal minute, j/25 seconds. Never sample past the last source time.
    require(750<n<=1500,"Unexpected source rate")
    j=np.arange((n-1)*1500//n+1,dtype=np.int64)
    return (j*n//1500).astype(np.int32)


def annotate(d,domain,info):
    d["domain"]=np.repeat(domain,len(d["y"]))
    for key in ("recording","camera","subject"):
        d[key]=np.asarray([domain+"/"+info[s][key] for s in d["scene"]])
    return d


def from_safer(cfg,split):
    src=checked(Path(cfg["safer_root"])/(split+".npz"),cfg["safer_hashes"][split])
    with np.load(src,allow_pickle=False) as f:
        d={k:f[k] for k in ("X","motion","y","track","end","scene","subject")}
    for name in np.unique(d["scene"]):
        info=cfg["safer"][name]
        take=d["scene"]==name
        require(info["split"]==split and (d["subject"][take]==info["subject"]).all(),"SAFER split")
        labels={}
        for a,b,y in info["intervals"]:
            for end in range((a+39)//40+31,b//40,8 if split=="train" else 16):
                labels[end]=y
        require(all(labels.get(end)==y for end,y in zip(d["end"][take],d["y"][take])),"SAFER label")
    d["segment"]=np.full(len(d["y"]),-1,np.int32)
    # SAFER stores 25 Hz grid indices only. Native MP4 indices are unavailable.
    d["upfall_jpeg_index"]=np.full((len(d["y"]),32),-1,np.int32)
    return annotate(d,"SAFER",cfg["safer"])


def up_clip(name,r,src,stride,screen,make_window):
    n=r["frames"]
    grid=native_grid(n)
    with np.load(checked(src,r["sha256"]),allow_pickle=False) as f:
        a={key:f[key] for key in ("track_id","segment","box","xy","scores","mask","good","ambiguous","jump")}
    require(all(len(v)==n for v in a.values()) and np.array_equal(a["good"],a["mask"].sum(1)>=6)
            and np.array_equal(a["mask"],a["scores"]>=.3) and
            np.array_equal(a["track_id"]>=0,a["segment"]>=0),name+" pose mask")
    # Re-evaluate identity and quality on the new time grid. Do not upsample jump flags twice.
    changed=np.r_[True,np.diff(grid)>0]
    frames=np.arange(len(grid))
    reasons=screen(a["segment"][grid],a["good"][grid],a["ambiguous"][grid],
                   a["jump"][grid]&changed,stride)
    starts=np.flatnonzero(reasons==0)*stride
    require(len(starts)>0,"No windows: "+name)
    indices=grid[starts[:,None]+np.arange(32)]
    b=a["box"].astype(np.float64)
    center=(b[:,:2]+b[:,2:])/2
    height=np.maximum(1,b[:,3]-b[:,1])
    skeleton=np.zeros((n,17,4),np.float32)
    skeleton[:,:,:2]=np.where(a["mask"][:,:,None],
        (a["xy"]-center[:,None,:])/height[:,None,None],0.)
    skeleton[:,:,2]=a["scores"]
    skeleton[:,:,3]=a["mask"]
    boxes={i:b[j] for i,j in enumerate(grid) if a["track_id"][j]>=0}
    joints={i:skeleton[grid[i]] for i in boxes}
    observed=(a["track_id"][grid]>=0).astype(np.float32)
    x=np.empty((len(starts),32,17,4),np.float32)
    motion=np.empty((len(starts),32,5),np.float32)
    for k,start in enumerate(starts):
        native=indices[k]
        ids=a["track_id"][native]
        require(ids[0]>=0 and np.all((ids==ids[0])|(ids<0)),name+" mixed ID")
        pair,why=make_window(boxes,joints,int(start+31),gap_max=3,max_missing=6,
                             min_pose_frames=26,width=224,height=224)
        require(not why,name+" "+str(why))
        x[k],motion[k,:,:4],_=pair
        motion[k,:,4]=observed[start:start+32]
    d=dict(X=x,motion=motion,y=np.full(len(starts),r["label"],np.int64),end=starts+31,
           track=a["track_id"][indices[:,0]],segment=a["segment"][indices[:,0]],
           scene=np.repeat(name,len(starts)),upfall_jpeg_index=indices+1)
    d=annotate(d,"UP-Fall",{name:r})
    meta=dict(clip=name,split=r["split"],camera=r["camera"],label=r["label"],native_frames=n,
              estimated_hz=n/60,ticks=len(frames),held_ticks=int((~changed).sum()),
              candidates=len(reasons),accepted=len(starts))
    for code,key in enumerate(("ambiguous","mixed_segment","jump","endpoint","coverage","gap"),1):
        meta[key]=int(np.sum(reasons==code))
    return d,meta


def parts(cfg,split,screen,make_window):
    require(split in ("train","validation") and cfg["test_used"] is False,"Development only")
    yield from_safer(cfg,split),None
    for name,r in sorted(cfg["up"].items()):
        if r["split"]==split:
            src=Path(cfg["up_root"])/split/(name+".npz")
            yield up_clip(name,r,src,8 if split=="train" else 16,screen,make_window)
