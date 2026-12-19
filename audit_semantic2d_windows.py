"""Independent checks on grid-age, shared observations, coverage and annotation assets."""
from collections import Counter
from pathlib import Path
import argparse
import numpy as np
from real_data import checksum,table,write_json
from safer_quality import require,read
from semantic2d_action_review import load


def run(root):
    records,a,digest=load(root)
    require(np.all(np.diff(a["grid_ns"],axis=1)==40_000_000),"Inconsistent grid")
    age=(a["grid_ns"]-a["rgb_ns"])/1e6
    require(age.min()>=0 and age.max()<=100,"Age")
    require(np.array_equal(a["source_new"][:,1:],np.diff(a["frame"],axis=1)>0),"Reuse mismatch")
    require(not a["lidar"][~a["lidar_mask"][:,:,0]].any(),"Nonzero missing beam")
    cohort=(~a["id_review"])&a["pose_qc"]&(a["lidar_mask"].sum(1)>=16).all(1)
    uses=Counter((int(t),int(f)) for t,seq in zip(a["track_id"],a["frame"]) for f in set(seq))
    shared=[]
    for i,r in enumerate(records):
        overlap=[int(f) for f in np.unique(a["frame"][i]) if uses[(int(r["track_id"]),int(f))]>1]
        if overlap:
            shared.append(dict(window_id=r["window_id"],track_id=r["track_id"],
                               shared_rgb_frames="|".join(map(str,overlap))))
    folder=root/"annotation"
    inventory=read(folder/"clips.sha256.json")
    require(len(inventory)==len(records),"Missing clips")
    require(digest in (folder/"index.html").read_text(encoding="utf8"),"Wrong UI version")
    for i,r in enumerate(records):
        p=folder/"clips"/f"{i}.js"
        require(checksum(p)==inventory[p.name],"Damaged clip")
        with p.open("rb") as stream:
            require(stream.read(80).startswith(('receive({"id":"'+r["window_id"]+'"').encode()),"Clip key")
    priority=[r for r,v in zip(records,cohort) if v]
    table(root/"priority.csv",priority,list(priority[0]))
    if shared:
        table(root/"shared_frames.csv",shared,list(shared[0]))
    result=dict(manifest=digest,checked_clips=len(inventory),priority=len(priority),
                priority_tracks=len(set(a["track_id"][cohort])),unique_track_frames=len(uses),
                repeated_track_frames=sum(v>1 for v in uses.values()),windows_with_shared_frames=len(shared),
                native_frames_per_window=np.percentile(a["source_new"].sum(1),[0,50,100]).tolist(),
                rgb_age_ms_p50_p95=np.percentile(age,[50,95]).tolist(),
                no_skeleton=int(np.count_nonzero(~a["X"][...,3].any(axis=(1,2)))),
                beam_age_ms_p50_p95={k:np.percentile(a["lidar"][:,:,5][a["lidar_mask"][:,:,g]],[50,95]).tolist()
                                      for g,k in enumerate(a["groups"])},
                page_sha256=checksum(folder/"index.html"),clip_index_sha256=checksum(folder/"clips.sha256.json"))
    write_json(root/"audit.json",result)
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
