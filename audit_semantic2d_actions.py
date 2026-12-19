"""Trace each human action label to its window, then count eligibility without splitting."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from real_data import checksum,table,write_json
from semantic2d_action_review import ACTIONS,load,validate,csvrows
from safer_quality import require


def run(root,source):
    records,a,digest=load(root)
    labels=validate(source,records,digest)
    folder=root/"annotations"/checksum(source)
    checked=list(csvrows(folder/"checked.csv"))
    require(len(checked)==len(labels)==len(records),"Expected one validated label per window")
    groups=list(map(str,a["groups"]))
    rows=[]
    for i,(r,c) in enumerate(zip(records,checked)):
        key=r["window_id"]
        label=labels[key]
        require(all(c[k]==v for k,v in label.items()) and int(c["array_index"])==i,"Review drift")
        stable=c["identity"]=="Same" and c["action"] in ACTIONS[:3]
        good=stable and bool(a["pose_qc"][i])
        counts=a["lidar_mask"][i].sum(0)
        require(int(good)==int(c["candidate"]) and
                all(int(r[g+"_steps"])==counts[j] for j,g in enumerate(groups)),"Eligibility drift")
        rows.append(dict(number=i+1,window_id=key,track_id=int(c["track_id"]),start_frame=c["start_frame"],
                    end_frame=c["end_frame"],action=c["action"],identity=c["identity"],
                    pose_steps=int(r["good_pose_steps"]),pose_qc=int(r["pose_qc"]),risks=r["risks"],
                    no_skeleton=int(not a["X"][i,:,:,3].any()),stable=int(stable),candidate=int(good),
                    common_half=int(good and (counts>=16).all()),array_index=i,
                    **{g:int(n) for g,n in zip(groups,counts)}))
    scores=[]
    for action in ACTIONS[:3]:
        base=[r for r in rows if r["stable"] and r["action"]==action]
        strict=[r for r in base if r["candidate"]]
        common=[r for r in strict if r["common_half"]]
        scores.append(dict(action=action,labeled=sum(r["action"]==action for r in rows),stable=len(base),
            no_skeleton=sum(r["no_skeleton"] for r in base),pose_qc=len(strict),
            pose_qc_ids=len({r["track_id"] for r in strict}),
            **{g+"_half":sum(r[g]>=16 for r in strict) for g in groups},
            common_half=len(common),common_half_ids=len({r["track_id"] for r in common}),
            l5_zero=sum(not r["L5"] for r in strict),
            l5_half_pose_failed=sum(r["L5"]>=16 and not r["candidate"] for r in base)))
    table(folder/"class_coverage.csv",scores,list(scores[0]))
    subsets=dict(all_windows=rows,pose_candidates=[r for r in rows if r["candidate"]],
                 common_half=[r for r in rows if r["common_half"]],
                 identity_review=[r for r in rows if r["identity"]!="Same"],
                 sitting_review=sorted((r for r in rows if r["action"]=="Sitting" and r["stable"]),
                    key=lambda r:(-r["common_half"],-r["candidate"],-r["L5"],r["number"])))
    diagnostics={}
    for name,sub in subsets.items():
        table(folder/(name+".csv"),sub,list(rows[0]))
        sources=Counter((r["track_id"],int(f)) for r in sub for f in set(a["frame"][r["array_index"]]))
        diagnostics[name]=dict(windows=len(sub),track_ids=len({r["track_id"] for r in sub}),
                               shared_track_frames=sum(n>1 for n in sources.values()))
    write_json(folder/"action_audit.json",dict(source=checksum(source),manifest=digest,
               groups=groups,half_min_steps=16,classes=scores,subsets=diagnostics,
               label_changes=0,training_split_created=False))
    print(folder,diagnostics)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("source",type=Path)
    args=parser.parse_args()
    run(args.root,args.source)
