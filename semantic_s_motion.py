"""Verified background flow, outside tracked boxes. Store increments, never an image."""
from pathlib import Path
import json
import hashlib
from time import perf_counter_ns
import numpy as np
import cv2
from standing_evidence import pair_flow
from diagnose_semantic_walk import get,REFERENCE,SHA,PARENT,rows
from semantic_p4 import dataset,BASE,REVIEW,t,prepare
from semantic_r_speed import inputs,T


def step(left,right):
    a,people,point=left
    b,others,_=right
    start=perf_counter_ns()
    v,n=pair_flow(a,b,people,others,point)
    return [*v,n,(perf_counter_ns()-start)/1e6]


def semantic(out):
    ref,_=get(REFERENCE,SHA)
    prior,p=get(PARENT,ref["parent"])
    z=dataset()
    np.testing.assert_array_equal(z["window_id"],p["window_id"])
    audit=t.read(t.checked(REVIEW/"audit.json",prior["audit"]))
    with np.load(t.checked(BASE/"pass1/windows.npz",audit["window_sha"])) as f:
        np.testing.assert_array_equal(f["window_id"][z["array_index"]],z["window_id"])
        hashes=f["jpeg_sha"][z["array_index"]]
    src=t.read(BASE/"verification.json")
    cfg=t.read(t.checked(BASE/"snapshot/config.json",src["snapshot"]["config.json"]))
    flow=np.zeros((*z["frame"].shape,4))
    for sc in cfg["scenes"]:
        code,files=sc["code"],sc["files"]
        group=np.flatnonzero(z["scene"]==code)
        needed=set(z["frame"][group].flatten())
        index=rows(t.checked(files["index"]["path"],files["index"]["sha"]))
        with t.checked(files["pose"]["path"],files["pose"]["sha"]).open(encoding="utf8") as fp:
            frames={j:json.loads(line) for j,line in enumerate(fp) if j in needed}
        with Path(files["archive"]["path"]).open("rb") as fp:
            for i in group:
                prev=None
                for j,f in enumerate(z["frame"][i]):
                    if j and f==z["frame"][i,j-1]:
                        continue
                    fr,r=frames[f],index[f]
                    t.require(fr["frame"]==int(r["frame"])==f and
                        fr["rgb_ns"]==z["rgb_ns"][i,j]==int(r["rgb_ns"]),"Clock")
                    fp.seek(int(r["offset"]))
                    payload=fp.read(int(r["size"]))
                    t.require(hashlib.sha256(payload).hexdigest()==hashes[i,j],"JPEG")
                    gray=cv2.imdecode(np.frombuffer(payload,np.uint8),0)
                    people=fr["tracks"]
                    person,=[a for a in people if a["track_id"]==z["track_id"][i]]
                    box=z["boxes"][i,j]
                    np.testing.assert_array_equal(np.float32(person["box"]),box)
                    now=gray,people,np.array([(box[0]+box[2])/2,box[3]])
                    if prev is not None and 0<z["rgb_ns"][i,j]-z["rgb_ns"][i,j-1]<=110000000:
                        flow[i,j]=step(prev,now)
                    prev=now
    _,world,stamp,good,odom=prepare(z)
    t.require(odom==prior["odom"],"Odometry")
    np.savez_compressed(out/"motion.npz",window=z["window_id"],flow=flow[...,:3],
                        world=world[:,:,0],stamp=stamp,good=good)
    np.save(out/"flow_ms.npy",flow[...,3])


def transfer(out):
    from prepare_safer_windows import prepared_frames
    _,ids,events,x,b,skip=inputs()
    rc=t.read(T/"verification.json")
    cfg=t.read(t.checked(T/"snapshot/config.json",rc["snapshot"]["config.json"]))
    root=Path(cfg["input"]).parent.parent
    receipt=t.read(root/"receipt.json")
    plan=t.read(t.checked(root/"plan.json",receipt["plan"]))
    t.require(plan["split"]=="validation" and not plan["test_used"],"Wrong split")
    flow=np.zeros((len(ids),69,3))
    pts=np.full(flow.shape[:2],-1.)
    for sc in plan["scenes"]:
        name=sc["scene"]
        cases=[i for i,e in enumerate(events) if e["scene"]==name]
        if not cases:
            continue
        path=root/(name+".npz")
        with np.load(t.checked(path,receipt["files"][path.name]["sha"])) as f:
            d=dict(f)
        wanted={}
        for i in cases:
            j=int(np.searchsorted(d["pts"],int(events[i]["start"])-1e-4))
            for k in range(skip[i],69):
                index=j-37+k
                np.testing.assert_array_equal(d["x"][index],x[i,k])
                t.require(d["count"][index]==1 and b[i,k,4]>0,"Target not unique")
                wanted[int(d["tick"][index])]=index
        video=t.checked(sc["video"],sc["sha"])
        values={}
        prev=None
        for tick,_,stamp,img in prepared_frames(video,sorted(n*40 for n in wanted)):
            j=wanted[tick]
            t.require(abs(d["pts"][j]-stamp)<1e-4,"Presentation timestamp")
            box=d["box"][j]/2
            gray=cv2.cvtColor(cv2.resize(img,(640,360)),cv2.COLOR_BGR2GRAY)
            now=gray,[dict(box=box)],np.array([(box[0]+box[2])/2,box[3]])
            vec=np.zeros(3)
            if prev and tick==prev[0]+1 and stamp>prev[1]:
                dx,dy,n,_=step(prev[2],now)
                vec=np.array([dx*2,dy*2,n])
            values[j]=vec
            prev=tick,stamp,now
        for i in cases:
            j=int(np.searchsorted(d["pts"],int(events[i]["start"])-1e-4))
            for k in range(skip[i],69):
                index=j-37+k
                pts[i,k]=d["pts"][index]
                if k>skip[i]:
                    flow[i,k]=values[index]
    t.require(np.all(pts[:,5:]>=0),"Incomplete events")
    np.savez_compressed(out/"safer.npz",ids=ids,flow=flow,pts=pts)
    return receipt["plan"]


def extract(out):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    semantic(out)
    plan=transfer(out)
    return ["semantic_s_motion.py","standing_evidence.py","semantic_p4.py","prepare_safer_windows.py",
            "semantic_r_speed.py"],dict(plan=plan,reference=SHA,opencv=cv2.__version__)
