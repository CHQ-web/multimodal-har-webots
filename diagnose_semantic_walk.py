"""Read-only diagnostic of every M10 walk-to-stand error in the frozen development replay."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from semantic_p4 import BASE, REVIEW, sources, t
from evaluate_semantic_walk import REFERENCE, PARENT, SHA
from semantic_three_way import stack_inputs
from semantic_three_report import measure
from semantic_fusion_heads import kinematics
from rise_features import score
from ost_semantic2d.model import Geometry
from walk_diagnostic import gait, ego, continuity, image_motion, beam_check, track_speed
from walk_review import render, page

RUN = t.RESULTS / "semantic_walk/run_20261227_023840"
LOCK = "477fea5a203f9b001527757b41ecb4dd0fae256014654a774b7ace0bf3f6c20e"


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def get(path, digest):
    proof = t.read(t.checked(path/"verification.json", digest))
    t.require(proof["status"] == "PASS" and not proof["test_used"] and proof["engine"] == t.REV, "Source")
    with np.load(t.checked(path/"predictions.npz", proof["files"]["predictions.npz"])) as f:
        return proof, dict(f)


def scores(out):
    proof, d = get(RUN, LOCK)
    ref, a = get(REFERENCE, SHA)
    parent, p = get(PARENT, ref["parent"])
    t.require(proof["parent"] == SHA and proof["seeds"] == ref["seeds"] == parent["seeds"], "Reference")
    model = t.read(t.checked(REFERENCE/"model.json", ref["files"]["model.json"]))
    ids = [list(p["window_id"]).index(key) for key in d["window_id"]]
    for k in ("window_id", "scene", "y", "track_id", "split"):
        np.testing.assert_array_equal(d[k], a[k])
        np.testing.assert_array_equal(d[k], p[k][ids])
    m = d["pred"][list(d["arms"]).index("M10")]
    np.testing.assert_array_equal(m, a["pred"][ref["arms"].index("M10")])
    base = a["pred"][0]
    design = stack_inputs(base, a["post"], a["cam"], a["radar"]*a["gate"])
    terms = (design[..., 1, :] - design[..., 0, :]) * model["coef"]
    margin = terms.sum(-1)
    np.testing.assert_allclose(margin, d["visual"]+d["laser"]*d["gate10"], atol=1e-8)
    # Interventions concern W/St only. Freeze the original missing and Sitting decisions.
    def replace(z):
        return np.where(np.isin(m, [0, 1]), (z > 0).astype(int), m)
    np.testing.assert_array_equal(replace(margin), m)
    checks = dict(M10=m, pose_neutral=replace(margin-terms[..., 1]),
                  no_box=replace(margin-terms[..., 2]), no_laser=replace(margin-terms[..., 3]),
                  no_pose_or_laser=replace(terms[..., 0]+terms[..., 2]))
    err = (d["y"] == 0) & (m == 1)
    cases = np.flatnonzero(err.any(0))
    t.require((len(cases), int(err.sum())) == (10, 42), "Different error cohort")
    summary, changes = [], []
    for split in np.unique(d["split"]):
        mask = d["split"] == split
        for arm, pred in checks.items():
            records = [measure(d["y"][mask], pp[mask], mm[mask])[0] for pp, mm in zip(pred, m)]
            summary.append(dict(split=split, arm=arm, fixed=int((err & mask & (pred == 0)).sum()),
                lost_stand=int((mask & (d['y'] == 1) & (m == 1) & (pred == 0)).sum()),
                **{k: np.mean([r[k] for r in records]) for k in ('walk_stand','stand_walk','macro_f1')}))
    for i in cases:
        for j, seed in enumerate(proof["seeds"]):
            changes.append(dict(window=d["window_id"][i], seed=seed, p4=base[j, i],
                prior=terms[j,i,0], pose=terms[j,i,1], box=terms[j,i,2], lidar=terms[j,i,3],
                margin=margin[j,i], **{k:v[j,i] for k,v in checks.items()}))
    t.write_rows(out/"contributions.csv", changes)
    t.write_rows(out/"interventions.csv", summary)
    return d, a, p["accepted"][ids], err, cases, parent, model


def raw_data(d, parent):
    audit = t.read(t.checked(REVIEW/"audit.json", parent["audit"]))
    t.require(audit["development_only"], "Development only")
    def product(f):
        return t.checked(REVIEW/f, audit["products"][f])
    manifest = {r["window_id"]:r for r in rows(product("manifest.csv"))}
    data = []
    for split in ("validation", "floor_reviewed"):
        with np.load(product(split + ".npz")) as f:
            data.append({k:f[k] for k in ("X","frame","rgb_ns","boxes","lidar_mask","scan","beam",
                                        "window_id","array_index","y","track_id","lidar")})
    z = {k:np.concatenate([part[k] for part in data]) for k in data[0]}
    for k in ("window_id","track_id","y"):
        np.testing.assert_array_equal(z[k], d[k])
    with np.load(t.checked(BASE/"pass1/windows.npz", audit["window_sha"])) as f:
        z["hash"] = f["jpeg_sha"][z["array_index"]]
        np.testing.assert_array_equal(f["window_id"][z["array_index"]], z["window_id"])
    return z, manifest


def inspect_scene(out, sc, bg, pose_path, odom_sha, info, cases, geo, shift):
    d, a, accepted, err, parent, model, z, manifest = info
    code = sc["code"]
    files = sc["files"]
    index = rows(t.checked(files["index"]["path"], files["index"]["sha"]))
    odom = dict(np.load(t.checked(Path(files["sensors"]["path"]).with_name("odom.npz"), parent["odom"][code])))
    t.require(odom_sha == parent["odom"][code], "Odometry")
    wanted = set(z["frame"][cases].flatten())
    with pose_path.open(encoding="utf8") as fp:
        frames = {i:json.loads(line) for i,line in enumerate(fp) if i in wanted}
    results, beams, cards = [], [], []
    with Path(files["archive"]["path"]).open("rb") as fp:
        for i in cases:
            key, tid = str(d["window_id"][i]), int(d["track_id"][i])
            label = manifest[key]
            t.require(label["action"]=="Walking" and label["split"]==d["split"][i] and
                      accepted[i].all(), "Window alignment")
            ids, take = np.unique(z["frame"][i], return_index=True)
            stamp, box, pose = (z[k][i,take] for k in ("rgb_ns","boxes","X"))
            t.require(len(ids)==int(label["native_observations"]), "Skipped observations")
            name = f"{code}_{tid}_{ids[0]}"
            images, people, marks, clock, xy, world, records = [], [], [], [], [], [], []
            for u, (f, s) in enumerate(zip(ids,take)):
                fr, r = frames[f], index[f]
                t.require(fr["frame"] == f and int(r["rgb_ns"]) == fr["rgb_ns"] == stamp[u], "RGB clock")
                fp.seek(int(r["offset"]))
                payload = fp.read(int(r["size"]))
                t.require(hashlib.sha256(payload).hexdigest()==z["hash"][i,s], "JPEG hash")
                images.append(cv2.imdecode(np.frombuffer(payload,np.uint8),1))
                people.append(fr["tracks"])
                target, = [p for p in fr["tracks"] if p["track_id"]==tid]
                np.testing.assert_allclose(target["box"],box[u],atol=1e-4)
                marks.append(None)
                if not z["lidar_mask"][i,s,0]:
                    continue
                j,k = int(z["scan"][i,s]),int(z["beam"][i,s,0])
                t.require(j==fr["scan_index"] and bg.sa[j]<=fr["arrival_ns"], "Time mismatch")
                rec, pixels, uv = beam_check(bg,geo,shift,j,k,target,[p for p in people[-1] if p is not target])
                marks[-1] = (pixels,uv)
                v = z["lidar"][i,s,0,1:3]
                np.testing.assert_allclose(bg.xy(j,np.array([k]))[0],v,atol=1e-5)
                pos = bg.rot[j]@v+bg.offset[j]
                rec.update(window=key, frame=f, x=pos[0], y=pos[1],
                           age_ms=(int(stamp[u])-int(bg.st[j]))/1e6-k*geo.dt*1000)
                t.require(0 <= rec["age_ms"] <= 50, "Stale return")
                records.append(rec)
                if not clock or clock[-1]!=bg.st[j]:
                    clock.append(bg.st[j])
                    xy.append(v)
                    world.append(pos)
            beams.extend(records)
            raw = kinematics(np.array(clock), np.array(world), np.ones(len(clock)))
            logit = score(raw[None],model["heads"]["L8"])[0].clip(-3,3)
            np.testing.assert_allclose(logit,a["radar"][i],atol=1e-5)
            results.append(dict(case=name, window=key, first=ids[0], last=ids[-1], frames=len(ids),
                errors=int(err[:,i].sum()), label=label["action"], identity=label["identity"],
                p4_steps=int(accepted[i].sum()), **continuity(box,pose,ids,stamp,tid,people),
                **gait(pose), **ego(odom,stamp), **image_motion(images,box,people),
                scans=len(clock), near=sum(r["near"] for r in records), matches=len(records),
                closer=sum(r["other_closer"] for r in records),
                persistent=sum(r["static_hits"]>=2 for r in records),
                median_leg_px=np.median([r["shank_px"] for r in records]),
                range_m=np.median([r["range_m"] for r in records]),
                raw_mps=track_speed(clock,xy), world_mps=track_speed(clock,world),
                world_span_s=(clock[-1]-clock[0])/1e9, lidar_logit=logit,
                posture=a["post"][i], camera_logit=a["cam"][i]))
            cards.append(render(out,name,ids,images,box,people,tid,marks))
    return results, beams, cards


def worker(out):
    cv2.setNumThreads(1)
    d, a, accepted, err, cases, parent, model = scores(out)
    z, manifest = raw_data(d, parent)
    info = (d,a,accepted,err,parent,model,z,manifest)
    receipt = t.read(BASE/"verification.json")
    cfg = t.read(t.checked(BASE/"snapshot/config.json",receipt["snapshot"]["config.json"]))
    lobby = Path(cfg["scenes"][0]["files"]["decisions"]["path"]).parents[1]
    co = t.read(t.checked(lobby/"snapshot/config.json", t.read(lobby/"verification.json")["snapshot"]["config.json"]))
    b = co["files"]["model"]
    calib = t.read(t.checked(b["path"], b["sha"]))
    geo = Geometry(calib)
    geo.dt = calib["scan"]["time_increment"]
    results, beams, cards = [], [], []
    for sc,(code,path,bg,sha) in zip(cfg["scenes"], sources(), strict=True):
        t.require(sc["code"]==code, "Scene order")
        if code!="Lobby":
            c = t.read(t.RESULTS/"semantic2d_floors_v1"/sc["name"]/"floor_validation.json")["spatial"]
            t.require(c["lobby_sha256"]==b["sha"] and c["shift_px"]==co["shift"],"Calibration")
        part = cases[d["scene"][cases]==code]
        r, h, v = inspect_scene(out,sc,bg,path,sha,info,part,geo,co["shift"])
        results.extend(r)
        beams.extend(h)
        cards.extend(v)
    t.write_rows(out/"diagnosis.csv", results)
    t.write_rows(out/"beams.csv", beams)
    page(out,cards)
    t.write_json(out/"verification.json",dict(status="PASS",engine=t.REV,test_used=False,parent=LOCK,
        labels_changed=False, ownership_ground_truth=False,windows=len(results),errors=int(err.sum()),
        calibration=b["sha"], shift=co["shift"],
        code={f:t.checksum(t.HERE/f) for f in ("diagnose_semantic_walk.py","walk_diagnostic.py","walk_review.py")},
        files={p.name:t.checksum(p) for p in sorted(out.iterdir())}))


if __name__=="__main__":
    if len(sys.argv)>1:
        worker(Path(sys.argv[1]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out = t.RESULTS/"walk_diagnostic"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
        out.mkdir(parents=True)
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(out)],t.HERE,timeout=1200)
        t.require((out/"verification.json").exists(),"No receipt")
        print("PASS",out)
