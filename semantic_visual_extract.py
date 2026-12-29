"""Paired image interventions on the RTMO branch only. No training or test access."""
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from evaluate_xrf_sitting import RESULTS, OST, HERE, engine, require
from ost_semantic_windows.model import features
from prepare_safer_windows import CudaPose

ARMS = tuple(f"V{i}" for i in range(8))
ROOT = RESULTS / "visual_dependency"
WEIGHT = "d0703d40d19f3921da51ae725402d5fdae4d2478c7442072d3101bd396f370d8"
GAMMA = np.rint(255*(np.arange(256)/255)**.7).astype(np.uint8)


def transform(im, arm):
    if arm == "V0":
        return im
    if arm == "V1":
        return cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if arm == "V2":
        return cv2.convertScaleAbs(im, alpha=.5)
    if arm == "V3":
        return cv2.convertScaleAbs(im, alpha=.5, beta=64)
    if arm == "V4":
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(2., (8, 8)).apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if arm == "V5":
        return cv2.GaussianBlur(im, (7, 7), 1.5)
    if arm == "V6":
        return cv2.LUT(im, GAMMA)
    if arm == "V7":
        return cv2.addWeighted(im, 2., cv2.GaussianBlur(im, (5, 5), 1.), -1., 0)
    raise ValueError(arm)


def records(z):
    """Retain compressed JPEGs and competing track boxes for crop C."""
    from diagnose_semantic_standing import BASE, rows, t
    receipt = t.read(BASE/"verification.json")
    cfg = t.read(t.checked(BASE/"snapshot/config.json", receipt["snapshot"]["config.json"]))
    for sc in cfg["scenes"][1:]:
        code, files = sc["code"], sc["files"]
        targets = defaultdict(list)
        for i in np.flatnonzero(z["scene"] == code):
            for f in np.unique(z["frame"][i]):
                targets[int(f)].append((i, np.flatnonzero(z["frame"][i] == f)))
        index = rows(t.checked(files["index"]["path"], files["index"]["sha"]))
        with t.checked(files["pose"]["path"], files["pose"]["sha"]).open(encoding="utf8") as src:
            meta = {j: json.loads(line) for j, line in enumerate(src) if j in targets}
        with Path(files["archive"]["path"]).open("rb") as fp:
            for f, refs in sorted(targets.items()):
                r, m = index[f], meta[f]
                fp.seek(int(r["offset"]))
                jpg = fp.read(int(r["size"]))
                sha = hashlib.sha256(jpg).hexdigest()
                t.require(m["frame"] == int(r["frame"]) == f, "Frame mismatch")
                tracks = m["tracks"]
                links = []
                for i, steps in refs:
                    k, = [j for j,p in enumerate(tracks) if p["track_id"] == z["track_id"][i]]
                    t.require((z["hash"][i,steps] == sha).all() and
                              (z["rgb_ns"][i,steps] == int(r["rgb_ns"])).all() and
                              int(r["rgb_ns"]) == m["rgb_ns"] and
                              (z["boxes"][i,steps] == np.float32(tracks[k]["box"])).all(), "Alignment")
                    links.append((i,steps,k))
                yield jpg, [dict(track_id=p["track_id"],box=p["box"]) for p in tracks], links


def estimate(net, image, people):
    from recover_occluded_pose import full_matches
    from semantic2d_crop_cache import predict
    from mot_crop_ablation import recover
    net.body.pose_model.score_thr = .7
    kp, scores = net.body(image)
    require(np.isfinite(kp).all() and np.isfinite(scores).all(), "Nonfinite pose")
    valid = (scores >= .3).sum(axis=1) >= 4
    boxes = [np.asarray(p["box"], np.float32) for p in people]
    matches = full_matches(boxes, dict(keypoints=kp[valid], scores=scores[valid]))
    raw = []
    for j,p in enumerate(people):
        k,s = matches.get(j, (np.zeros((17,2)), np.zeros(17)))
        raw.append(dict(track_id=p["track_id"], box=p["box"], source="full" if j in matches else "missing",
                        keypoints=k, scores=s, mask=s>=.3, valid_joints=int((s>=.3).sum())))
    net.body.pose_model.score_thr = .5
    candidates = [predict(net,image,p) for p in raw if p["valid_joints"] < 6]
    result = recover(raw,candidates,image)["C"] if candidates else raw
    return raw,result,sum("shape" in c for c in candidates)


def collect(out):
    from diagnose_semantic_standing import inputs, LOCK, t
    cv2.setNumThreads(1)
    z = inputs()[0]
    net = CudaPose()
    t.checked(Path(net.body.pose_model.session._model_path), WEIGHT)
    images = list(records(z))
    t.require(len(images) == 1817, "Unexpected frame count")
    t.write_json(out/"config.json",dict(parent=LOCK, engine=t.REV, frames=len(images),
                 source=t.checksum(Path(__file__)), runtime=net.info, weights=WEIGHT, arms=ARMS))
    for arm in ARMS:
        x = np.zeros_like(z["X"])
        full = np.zeros_like(x[..., 3],dtype=bool)
        crop = np.zeros(x.shape[:2],dtype=bool)
        seen = np.zeros_like(crop)
        start = time.monotonic()
        calls = 0
        for n,(jpg,pp,links) in enumerate(images,1):
            im = cv2.imdecode(np.frombuffer(jpg, np.uint8),1)
            t.require(im.shape == (360,640,3),"Image size")
            raw,final,ncalls = estimate(net, transform(im, arm), pp)
            calls += ncalls
            for i, steps, k in links:
                p = final[k]
                full[i,steps] = raw[k]["mask"]
                crop[i,steps] = p["source"] == "crop"
                x[i,steps] = features(*[np.asarray([p[key]],float) for key in ("box","keypoints","scores")],
                                      np.asarray([p["mask"]],bool))[0]
                seen[i,steps] = True
            if n % 250 == 0 or n == len(images):
                with (out/"progress.log").open("a",encoding="utf8") as fp:
                    print(arm,n,calls,round(time.monotonic()-start,1),file=fp)
        t.require(seen.all() and np.isfinite(x).all(), "Incomplete arm")
        np.savez_compressed(out/(arm+".npz"), X=x,full=full,crop=crop,calls=calls,window=z["window_id"])
        if arm == "V0":
            np.testing.assert_allclose(x,z["X"],atol=1e-6,rtol=0)
    t.write_json(out/"extraction.json",{a:t.checksum(out/(a+".npz")) for a in ARMS})


if __name__ == "__main__":
    if len(sys.argv) == 1:
        engine(OST.resolve())
        from open_scientisttwo.runner import execute
        folder = ROOT/datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        print(folder,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(folder)],HERE,timeout=5400)
        require((folder/"extraction.json").is_file(),"Incomplete extraction")
        print("Extracted", folder)
    else:
        dest = Path(sys.argv[1]).resolve()
        require(dest.parent == ROOT.resolve() and not any(dest.iterdir()), "Need a new output directory")
        collect(dest)
