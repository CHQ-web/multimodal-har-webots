"""Open-ScientistTwo replay of the Semantic2D development set, without model fitting."""
import argparse
from collections import Counter
import csv
from itertools import groupby
import json
from pathlib import Path

from model import gate, GROUPS
from score import score, ratio
from real_data import checksum, write_json


def check(condition,msg):
    if not condition:
        raise ValueError(msg)


def run(files,dest):
    state = {k:{} for k in GROUPS}
    totals = {k:Counter() for k in GROUPS}
    frames = {k:set() for k in GROUPS}
    pairs = {k:set() for k in GROUPS}
    accepted_beams = set()
    pred = {}
    n = 0
    with files["poses"].open(encoding="utf8") as poses, files["matches"].open(encoding="utf-8-sig") as data, \
            (dest/"decisions.csv").open("w",encoding="utf-8-sig",newline="") as output:
        fields = ["frame","track_id","rgb_ns","scan","status","beam","range_m","joints","lower",*GROUPS,"L5_score"]
        w = csv.DictWriter(output,fieldnames=fields)
        w.writeheader()
        stream = csv.DictReader(data)
        for frame,line in enumerate(poses):
            obj = json.loads(line)
            t = obj["rgb_ns"]
            check(frame==obj["frame"],"Misaligned frames")
            accepted_beams.clear()
            for person in obj["tracks"]:
                tid = person["track_id"]
                r = next(stream)
                check((frame,tid,t,obj["scan_index"])==tuple(int(r[h]) for h in fields[:4]),"Track mismatch")
                check(len(person["mask"])==17 and set(person["mask"])<={0,1},"Bad mask")
                valid = r["status"]=="accepted"
                rec = dict(frame=frame,track_id=tid,rgb_ns=t,scan=r["scan"],status=r["status"],
                           beam=r["beam"] if valid else "",range_m=r["range_m"] if valid else "",
                           joints=sum(person["mask"]),lower=sum(person["mask"][11:]))
                if valid:
                    check(r["beam"] not in accepted_beams and 0<=float(r["beam_age_ms"])<=50,"Shared or late beam")
                    accepted_beams.add(r["beam"])
                for key in GROUPS:
                    c = totals[key]
                    if not valid:
                        rec[key] = "base_reject"
                        c["base_reject"] += 1
                        continue
                    dist = float(r["range_m"])
                    prev = state[key].get(tid)
                    action,value = gate(key,person,dist,float(r["score_cost"]),float(r["margin"]),t,prev)
                    if key=="L5":
                        rec["L5_score"] = value
                    c[action] += 1
                    rec[key] = action
                    adjacent = prev and prev[0]==frame-1 and t-prev[1]<=150000000
                    if adjacent:
                        c["opportunities"] += 1
                        c["blocked_jump"] += int(action!="accept" and abs(dist-prev[2])>.5)
                    if action=="accept":
                        if adjacent:
                            c["adjacent"] += 1
                            c["jump"] += int(abs(dist-prev[2])>.5)
                            pairs[key].add((frame,tid))
                        state[key][tid] = (frame,t,dist)
                        frames[key].add(frame)
                check((frame,tid) not in pred,"ID repeated")
                pred[(frame,tid)] = rec
                w.writerow(rec)
                n+=1
        check(next(stream,None) is None and n==33165 and frame==13521,"Truncated inputs")
    base = totals["L1"]
    check((base["accept"],base["jump"],base["adjacent"])==(13275,377,10957),"L1 drift")
    summary = {}
    for k,c in totals.items():
        check(pairs[k]<=pairs["L1"],"Added adjacency")
        check(sum(c[h] for h in ("accept","base_reject","range","pose","score"))==n,"Lost rows")
        summary[k] = dict(accepted=c["accept"],coverage=c["accept"]/n,retained=c["accept"]/base["accept"],
                          frames=len(frames[k]),ids=len(state[k]),adjacent=c["adjacent"],jumps=c["jump"],
                          jump_rate=ratio(c["jump"],c["adjacent"]),excluded_baseline_jumps=377-c["jump"],
                          excluded_baseline_stable=10580-(c["adjacent"]-c["jump"]),
                          range_reject=c["range"],pose_reject=c["pose"],score_reject=c["score"])
    # Labels enter only after all decisions have been written.
    reviews = {src:score(files[src],files["cards"],src,pred,dest/(src+"_cases.csv"))
               for src in ("assistant_visual","human") if src in files}
    return dict(groups=summary,rows=n,frames=frame+1,reviews=reviews,
                l1_coverage=summary["L1"]["coverage"],development_only=True,verified_for_fusion=False)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode",choices=["full"],required=True)
    p.add_argument("--split",choices=["validation"],required=True)
    p.parse_args()
    files = {}
    for name,v in json.loads(Path("config.json").read_text())["files"].items():
        files[name] = Path(v["path"])
        check(checksum(files[name])==v["sha"],"Input changed "+name)
    dest = Path.cwd().parent/("pass2" if (Path.cwd().parent/"pass1").exists() else "pass1")
    dest.mkdir()
    result = run(files,dest)
    result["products"] = {f.name:checksum(f) for f in sorted(dest.iterdir())}
    write_json(dest/"summary.json",result)
    print(json.dumps(result,allow_nan=False))
