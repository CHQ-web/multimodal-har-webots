"""Build a local catalog and a subject-separated SAFER development subset. No training."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import zipfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

BASE = Path(os.environ.get("HAR_DATA_ROOT", "D:/HAR_Research"))
REPO = "SAFER-Activities/SAFER-Activities"
LAB = "raw/Safer-Activities-Full-Dataset/normal/"
OOD = "raw/SAFER-Activites-Test-Dataset/"
SPLITS = [f"splits/non_wheelchair_subject_{x}.txt" for x in ("train", "test")]
CLASSES = ("Walking", "Standing", "Sitting")
TAGS = {"walk": 0, "walking": 0, "stand": 1, "standing": 1, "sit": 2, "sitting": 2}
GIB = 1024**3


def pose_root(base, device):
    return base / "processed" / {"cpu": "safer", "cuda": "safer_cuda"}[device]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def table(path, rows, fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def checksum(path, git=False):
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            h.update(b)
    return h.hexdigest()


def verify(path, item):
    lfs = item.get("lfs")
    if path.stat().st_size != item["size"] or checksum(path, not lfs) != (
        lfs["sha256"] if lfs else item["blobId"]
    ):
        raise ValueError(f"File does not match published revision: {path}")


def safe_child(root, name):
    dest = (root / name).resolve()
    if not dest.is_relative_to(root.resolve()) or ".." in Path(name).parts:
        raise ValueError("Unexpected relative path")
    return dest


def normal_id(name):
    return Path(name.strip().replace("\\", "/")).stem.casefold()


def match_views(items):
    rows = []
    for prefix, role in [(LAB, "in_lab"), (OOD, "external_test")]:
        annotations = {normal_id(k): k for k in items if k.startswith(prefix+"CSVs/") and k.endswith(".csv")}
        for key in sorted(items):
            if not key.startswith(prefix+"Videos/") or not key.endswith(".mp4"):
                continue
            stem = normal_id(key)
            view = re.fullmatch(r"(.+)_(?:d|cam(?:era)?_?)(\d+)", stem)
            if not view or view[1] not in annotations:
                raise ValueError(f"Missing recording-to-view match: {key}")
            pid = re.search(r"_p(\d+)$", view[1])
            if not pid:
                raise ValueError(f"Missing subject: {key}")
            rows.append(dict(video=key, recording=view[1], camera=int(view[2]),
                             subject=f"{role}_p{int(pid[1]):03d}", annotation=annotations[view[1]],
                             bytes=items[key]["size"], role=role, split=role if role=="external_test" else "unassigned"))
    return rows


def assign_splits(rows, train, test):
    """Validate official subject split before assigning entire development subjects."""
    lab = [r for r in rows if r["role"]=="in_lab"]
    ids = {normal_id(r["video"]) for r in lab}
    if train & test or not train or not test or train | test != ids:
        raise ValueError("Official subject lists overlap or do not cover exactly the lab videos")
    people = [{r["subject"] for r in lab if normal_id(r["video"]) in group} for group in (train,test)]
    if people[0] & people[1] or len(people[0]) < 2:
        raise ValueError("Subject leakage or too few train subjects")
    ranked = sorted(people[0], key=lambda p: hashlib.sha256(("har-v1:"+p).encode()).hexdigest())
    validation = set(ranked[:max(1, round(len(ranked)*.2))])
    for r in lab:
        p = r["subject"]
        r["split"] = "test" if p in people[1] else "validation" if p in validation else "train"
    if len({r["recording"] for r in lab}) != len({(r["recording"],r["split"]) for r in lab}):
        raise ValueError("Multi-view leakage")


def time_ms(value):
    parts = value.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Expected HH:MM:SS.mmm, got {value}")
    h,m,s = map(Decimal,parts)
    if h < 0 or not 0 <= m < 60 or not 0 <= s < 60:
        raise ValueError("Invalid time")
    return int((3600*h+60*m+s)*1000)


def segments(path):
    """Conservative half-open intervals; withhold overlapping or ambiguous actions."""
    with path.open(newline="",encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        cols = [x.strip().lower().replace("_"," ") for x in next(reader)]
        ai,si,ei = [cols.index(c) for c in ("action","start time","end time")]
        spans = []
        for row in reader:
            if not any(x.strip() for x in row):
                continue
            # Some released CSVs contain numbered spacer rows like "108,,,".
            if len(row)>max(ai,si,ei) and not any(row[j].strip() for j in (ai,si,ei)):
                continue
            a,b = time_ms(row[si]),time_ms(row[ei])
            if b <= a:
                raise ValueError(f"Invalid action boundaries in {path}")
            spans.append((a,b,TAGS.get(row[ai].strip().casefold())))
    spans.sort(key=lambda t:t[:2])
    result = []
    last = 0
    for i,(a,b,y) in enumerate(spans):
        if y is not None and a>=last and b-a>=1280 and (i+1==len(spans) or spans[i+1][0]>=b):
            result.append([a,b,y])
        last = max(last,b)
    return result


def pilot(rows, labels, budget):
    # One camera per recording, balanced by subject first. Never choose from either test set.
    best = {}
    for r in rows:
        if r["split"] not in ("train","validation") or not labels[r["annotation"]]:
            continue
        name = r["recording"]
        if name not in best or (r["camera"]!=1,r["bytes"]) < (best[name]["camera"]!=1,best[name]["bytes"]):
            best[name] = r
    chosen, seen, totals = [],set(),Counter()
    left = list(best.values())
    while left:
        def rank(r):
            classes = set(y for _,_,y in labels[r["annotation"]])
            return (sum(totals[r["split"],y]==0 for y in classes),r["subject"] not in seen,
                    len(classes),-r["bytes"])
        r = max(left, key=rank)
        left.remove(r)
        if r["bytes"] > budget:
            continue
        chosen.append(dict(r, intervals=labels[r["annotation"]]))
        budget -= r["bytes"]
        seen.add(r["subject"])
        totals.update((r["split"],y) for _,_,y in labels[r["annotation"]])
    return chosen


def fetch(folder, revision, items, keys):
    from huggingface_hub import get_token, hf_hub_download
    keys = sorted(set(keys))
    if not get_token():
        raise RuntimeError("Log in locally with hf auth login after obtaining dataset access.")
    missing = sum(items[k]["size"] for k in keys if not safe_child(folder,k).exists())
    if shutil.disk_usage(folder).free < 25*GIB + 2*missing:
        raise RuntimeError("Insufficient disk space including staging allowance")
    total = sum(items[k]["size"] for k in keys)
    done = 0
    video_job = bool(keys) and all(k.endswith(".mp4") for k in keys)
    def report(stage, index, key):
        if video_job:
            write_json(folder.parent.parent/"manifests/safer_transfer.json",
                       dict(pid=os.getpid(),stage=stage,current=Path(key).name,
                            verified=index,files=len(keys),verified_bytes=done,total_bytes=total))
    for i, key in enumerate(keys,1):
        dest = safe_child(folder,key)
        report("checking" if dest.exists() else "downloading",i-1,key)
        if not dest.exists():
            print(f"[{i}/{len(keys)}] Downloading {dest.name}", flush=True)
            hf_hub_download(repo_id=REPO,repo_type="dataset",revision=revision,filename=key,
                            local_dir=folder,token=True)
        verify(dest,items[key])
        done += items[key]["size"]
        report("complete" if i==len(keys) else "verified",i,key)
        print(f"[{i}/{len(keys)}] Verified {done*100/total:.1f}% of batch bytes",flush=True)


def prepare(base, action="audit", budget=10):
    m = base/"manifests"
    root = base/"datasets"/"SAFER_Activities"
    jr = base/"datasets"/"JRDB"
    for path in (m, root, jr/"development", jr/"heldout", base/"processed"/"safer",
                 base/"processed"/"jrdb",base/"models",base/"results"):
        path.mkdir(parents=True,exist_ok=True)
    os.environ["HF_HUB_CACHE"] = str(base/"cache/huggingface/hub")
    os.environ["HF_XET_CACHE"] = str(base/"cache/huggingface/xet")
    meta = m/"safer_public_metadata.json"
    if not meta.exists():
        import requests
        r = requests.get(f"https://huggingface.co/api/datasets/{REPO}?blobs=true", timeout=30)
        r.raise_for_status()
        write_json(meta, r.json())
    spec = json.loads(meta.read_text(encoding="utf8"))
    if spec["id"] != REPO:
        raise ValueError("Wrong dataset")
    items = {f["rfilename"]: f for f in spec["siblings"]}
    rows = match_views(items)
    if not rows:
        raise ValueError("Check published directory layout")
    if action == "annotations":
        fetch(root,spec["sha"],items,SPLITS)
    ready = all((root/k).is_file() for k in SPLITS)
    if ready:
        for k in SPLITS:
            verify(root/k,items[k])
        assign_splits(rows,*[{normal_id(x) for x in (root/k).read_text(encoding="utf-8-sig").splitlines()
                              if x.strip()} for k in SPLITS])
    dev = {r["annotation"] for r in rows if r["split"] in ("train","validation")}
    if action=="annotations":
        fetch(root,spec["sha"],items,dev)
    labels = {}
    for k in sorted(dev):
        if (root/k).is_file():
            verify(root/k,items[k])
            labels[k] = segments(root/k)
    selected = pilot(rows,labels,int(budget*GIB)) if dev and dev==labels.keys() else []
    if action=="videos":
        if not selected:
            raise ValueError("No pilot selected. Run annotations and inspect labels first.")
        fetch(root,spec["sha"],items,[s["video"] for s in selected])
    for s in selected:
        s["available"] = (root/s["video"]).is_file()
        if s["available"]:
            verify(root/s["video"],items[s["video"]])
    table(m/"safer_catalog.csv",rows,list(rows[0]))
    table(m/"safer_annotation_queue.csv",
          [dict(path=k,bytes=items[k]["size"]) for k in SPLITS+sorted(dev)],["path","bytes"])
    report = {"safer_revision":spec["sha"], "video_counts":dict(Counter(r["split"] for r in rows)),
              "lab_csvs":len({r["annotation"] for r in rows if r["role"]=="in_lab"}),
              "lab_video_bytes":sum(r["bytes"] for r in rows if r["role"]=="in_lab"),
              "official_lists_verified":ready,"dev_csvs_verified":len(labels),
              "pilot_videos":len(selected),"pilot_bytes":sum(x["bytes"] for x in selected),
              "pilot_verified":sum(x["available"] for x in selected),
              "stable_segments_by_class":dict(Counter(CLASSES[y] for spans in labels.values() for _,_,y in spans)),
              "jrdb_development_bags":len(list((jr/"development").rglob("*.bag")))}
    table(m/"jrdb_intake.csv",[
        dict(resource=name,location=where,role=role,files=sum(f.is_file() for f in jr.glob(where)))
        for name,where,role in [
            ("RGB frames","development/images/*/*/*.*","external development"),
            ("Frame timestamps","development/timestamps/*/frames_img.json","external development"),
            ("SICK laser","development/rosbags/*.bag","external development"),
            ("Camera calibration","development/calibration/**/*","verify before projection"),
            ("Boxes and IDs","development/labels/labels_2d/**/*.json","scoring only"),
            ("Individual actions","development/labels/labels_2d_social/*.json","scoring only"),
            ("Test annotation archive","heldout/test_labels.zip","quarantine")
        ]],["resource","location","role","files"])
    held = jr/"heldout/test_labels.zip"
    if held.is_file():
        with zipfile.ZipFile(held) as z:
            report["jrdb_heldout_archive"] = dict(bytes=held.stat().st_size,entries=len(z.infolist()),
                                                 sha256=checksum(held),use="quarantined; never used for fitting")
    report["next"] = ("annotations" if not ready or len(labels)!=len(dev) else
                      "check labels/budget" if not selected else
                      "videos" if report["pilot_verified"]!=len(selected) else "extract development poses")
    report["external_test_bytes"] = sum(r["bytes"] for r in rows if r["role"]=="external_test")
    report["jrdb_use"] = "separate evaluation; never pair scans with SAFER"
    report["audit_only_no_training"] = True
    write_json(m/"safer_pilot.json",dict(revision=spec["sha"],classes=CLASSES,budget_gib=budget,videos=selected))
    write_json(m/"data_status.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["audit","annotations","videos"],nargs="?",default="audit")
    parser.add_argument("--budget-gib",type=float,default=10)
    parser.add_argument("--root",type=Path,default=BASE)
    args=parser.parse_args()
    prepare(args.root.resolve(),args.action,args.budget_gib)
