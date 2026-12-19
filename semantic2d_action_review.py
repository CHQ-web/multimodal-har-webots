"""Build a fully local clip viewer or check its exported action labels."""
import argparse
import base64
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from real_data import checksum,write_json,table
from safer_quality import require,read,check_features
from run_semantic2d_windows import RGB,verify

ACTIONS = ("Walking","Standing","Sitting","Transition","Other","Uncertain")
IDENTITY = ("Same","Switch","Uncertain")
FIELDS = ["window_id","track_id","start_frame","end_frame","action","identity","step","manifest"]


def csvrows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        yield from csv.DictReader(stream)


def load(root):
    info = verify(root)
    folder = root/"pass1"
    records = list(csvrows(folder/"windows.csv"))
    with np.load(folder/"windows.npz",allow_pickle=False) as z:
        arrays = {k:z[k] for k in z.files}
    require([r["window_id"] for r in records]==arrays["window_id"].tolist(),"Inconsistent keys")
    require(len(records)==info["windows"] and len(records)==len(set(arrays["window_id"])),"Duplicate keys")
    basic = (arrays["X"][...,3].sum(2)>=6).sum(1)>=16
    require(int(basic.sum())==info["pose_basic"],"Pose count mismatch")
    check_features(arrays["X"][basic],arrays["motion"][basic])
    for g,stats in enumerate(info["coverage"]):
        m = arrays["lidar_mask"][:,:,g]
        selected = arrays["source_new"]&m
        require(np.all(m<=arrays["lidar_mask"][:,:,0]) and int(selected.sum())==stats["unique_observations"]
                and int(m.sum())==stats["steps"] and (m.sum(1)>=16).sum()==stats["half_windows"],"Coverage drift")
    return records,arrays,info["products"]["windows.npz"]


def build(root):
    records,a,digest = load(root)
    cfg = read(root/"snapshot/config.json")
    require(checksum(RGB/"frames.csv")==cfg["files"]["index"]["sha"]
            and checksum(RGB/"images.bin")==cfg["archive_sha256"],"RGB input changed")
    index = list(csvrows(RGB/"frames.csv"))
    events = defaultdict(set)
    for item in csvrows(root/"pass1/identity_events.csv"):
        events[item["window_id"]].add(int(item["step"]))
    folder = root/"annotation"
    packs = folder/"clips"
    packs.mkdir(parents=True,exist_ok=True)
    inventory,items = {},[]
    with (RGB/"images.bin").open("rb") as archive:
        for i,row in enumerate(records):
            key = row["window_id"]
            frames = a["frame"][i]
            unique,inverse = np.unique(frames,return_inverse=True)
            content = []
            for f in unique:
                rgb = index[f]
                require(int(rgb["frame"])==f and np.all(a["rgb_ns"][i,frames==f]==int(rgb["rgb_ns"])),"Wrong frame")
                archive.seek(int(rgb["offset"]))
                payload = archive.read(int(rgb["size"]))
                require(payload.startswith(b"\xff\xd8") and payload.endswith(b"\xff\xd9"),"Not JPEG")
                content.append(base64.b64encode(payload).decode("ascii"))
            joints = a["X"][i]
            b = a["boxes"][i]
            ctr = (b[:,:2]+b[:,2:])*.5
            pts = (joints[:,:,:2]*(b[:,3]-b[:,1])[:,None,None]+ctr[:,None,:]).round().astype(int)
            data = dict(id=key,images=content,idx=inverse.reshape(-1).tolist(),frames=frames.tolist(),
                        box=np.round(b,1).tolist(),pose=[[pt.tolist() if flag else None for pt,flag in zip(x,m)]
                                                     for x,m in zip(pts,joints[:,:,3])])
            dest = packs/f"{i}.js"
            dest.write_text("receive("+json.dumps(data,separators=(",",":"))+");",encoding="ascii")
            inventory[dest.name] = checksum(dest)
            items.append(dict(id=key,i=i,track=int(row["track_id"]),first=int(frames[0]),last=int(frames[-1]),
                              n=len(unique),good=int(row["good_pose_steps"]),qc=bool(int(row["pose_qc"])),
                              risks=row["risks"].split("|") if row["risks"] else [],
                              steps=sorted(events[key]),counts=[int(row[k+"_steps"]) for k in a["groups"]]))
            if (i+1)%150==0:
                print("Clips",i+1,flush=True)
    write_json(folder/"clips.sha256.json",inventory)
    template = Path(__file__).with_name("semantic2d_action.html").read_text(encoding="utf8")
    (folder/"index.html").write_text(template.replace("__ITEMS__",json.dumps(items,separators=(",",":")))
                                     .replace("__DIGEST__",digest),encoding="utf8")
    print("Ready",len(items),folder/"index.html")


def validate(path,records,digest):
    lookup = {row["window_id"]:row for row in records}
    answers = {}
    for r in csvrows(path):
        require(set(r)==set(FIELDS) and r["manifest"]==digest,"Invalid columns or dataset")
        key = r["window_id"]
        require(key in lookup and key not in answers,"Unknown or repeated window")
        require(all(lookup[key][k]==r[k] for k in FIELDS[1:4]),"Track/time mismatch")
        require(r["action"] in ACTIONS and r["identity"] in IDENTITY and r["step"] in map(str,range(1,33)),
                "Invalid action, ID status or viewing position")
        answers[key] = r
    require(answers,"No labels")
    return answers


def audit(root,path):
    records,a,digest = load(root)
    answers = validate(path,records,digest)
    rows = []
    for i,w in enumerate(records):
        r = answers.get(w["window_id"])
        if r is None:
            continue
        # Even automatically low-risk clips need explicit human confirmation.
        include = r["action"] in ACTIONS[:3] and r["identity"]=="Same" and a["pose_qc"][i]
        rows.append(dict(**r,array_index=i,pose_qc=int(a["pose_qc"][i]),id_review=int(a["id_review"][i]),
                         candidate=int(include),action_code=ACTIONS.index(r["action"]) if include else -1))
    folder = root/"annotations"/checksum(path)
    folder.mkdir(parents=True,exist_ok=True)
    table(folder/"checked.csv",rows,list(rows[0]))
    result = dict(manifest=digest,reviewed=len(rows),remaining=len(records)-len(rows),
                  actions=Counter(r["action"] for r in rows),identity=Counter(r["identity"] for r in rows),
                  pose_qc_and_human_same=Counter(r["action"] for r in rows if r["candidate"]),
                  training_split_created=False)
    write_json(folder/"label_summary.json",result)
    print(result,folder)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--check",type=Path)
    args = parser.parse_args()
    if args.check:
        audit(args.root,args.check)
    else:
        build(args.root)
