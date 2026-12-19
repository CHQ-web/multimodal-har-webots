"""Check both replays and compare C vs corrected on identical scan clusters and ankles."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from ost_semantic2d.model import Geometry, match, project
from real_data import BASE, checksum, write_json
from safer_quality import read, require


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def verify(run):
    proof = read(run/"verification.json")
    require(proof["status"] == "PASS" and proof["passes"] == 2, "Unverified run")
    for name, h in proof["snapshot"].items():
        require(checksum(run/"snapshot"/name) == h, name)
    for name in ("model.py", "semantic2d_calibration.py"):
        parent = Path(__file__).parent
        path = parent/"ost_semantic2d"/name if name == "model.py" else parent/name
        require(checksum(path) == proof["snapshot"][name], "Analysis code changed")
    for folder in (run/"pass1", run/"pass2"):
        require(checksum(folder/"summary.json") == proof["summary"], "Different summaries")
        result = read(folder/"summary.json")
        for name, h in result["products"].items():
            require(checksum(folder/name) == h, name)
    paths = {}
    for key, item in read(run/"snapshot/config.json")["files"].items():
        paths[key] = Path(item["path"])
        require(checksum(paths[key]) == item["sha"], key)
    return paths, result


def draw(image, tracks, clusters, choices, shift, geom, scan, title):
    image = image.copy()
    for person, (status, q, _, _) in zip(tracks, choices):
        x, y, X, Y = np.round(person["box"]).astype(int)
        good = status == "accepted"
        caution = status == "ambiguous"
        color = (110, 245, 75) if good else (20, 155, 255) if caution else (172, 172, 172)
        label = str(person["track_id"])
        if good or caution:
            a, b, _, dist, _, _, u, v, fu, fv = clusters[q]
            ks = np.arange(int(a), int(b)+1)
            xyz = np.column_stack([geom.cs[ks]*scan[ks, None], np.zeros(len(ks))])
            dots = project(xyz, *geom.params) + [0, shift]
            for dot in dots[np.isfinite(dots).all(1)]:
                cv2.circle(image, tuple(np.rint(dot).astype(int)), 2, (0, 255, 255), -1)
            cv2.drawMarker(image, (round(fu), round(fv+shift)), (255, 255, 255), cv2.MARKER_CROSS, 10, 2)
            label += f" / {dist:.1f}m" if good else " / ?"
        for pt, valid in zip(person["keypoints"][15:17], person["mask"][15:17]):
            if valid:
                cv2.circle(image, tuple(np.rint(pt).astype(int)), 4, (255, 180, 20), 2)
        cv2.rectangle(image, (x, y), (X, Y), color, 2 if good else 1)
        org = (max(0, min(556, x)), max(16, y-4))
        for c, th in [((0, 0, 0), 3), (color, 1)]:
            cv2.putText(image, label, org, cv2.FONT_HERSHEY_SIMPLEX, .47, c, th, cv2.LINE_AA)
    panel = cv2.copyMakeBorder(image, 33, 0, 0, 0, cv2.BORDER_CONSTANT, value=(39, 32, 24))
    cv2.putText(panel, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .57, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def analyze(run):
    paths, s = verify(run)
    rgb = BASE/"processed/semantic2d_rgb_v1"
    manifest = read(rgb/"manifest.json")
    require(manifest["sequence"] == s["sequence"] and checksum(rgb/"images.bin") == manifest["archive_sha256"]
            and checksum(rgb/"frames.csv") == manifest["index_sha256"], "Different RGB archive")
    frames = list(rows(rgb/"frames.csv"))
    geom = Geometry(read(paths["model"]))
    shift = s["calibration"]["deploy_shift_px"]
    with np.load(paths["scans"], allow_pickle=False) as scans:
        raw, valid = scans["raw"], scans["valid"]
    group = defaultdict(list)
    previous, jumps = {}, []
    for r in rows(run/"pass1/matches.csv"):
        group[int(r["frame"])].append(r)
        if r["status"] == "accepted":
            tid = int(r["track_id"])
            p = previous.get(tid)
            if p and int(p["frame"])+1 == int(r["frame"]) and int(r["rgb_ns"])-int(p["rgb_ns"]) <= 150000000:
                jumps.append((abs(float(r["range_m"])-float(p["range_m"])), int(r["frame"]), tid))
            previous[tid] = r
    require(sum(d > .5 for d, _, _ in jumps) == s["association"]["corrected"]["range_jump_gt_0_5m"],
            "Range jump count mismatch")
    jump, peak, target = max(jumps)
    jump_panels = []
    counts = Counter()
    errors, examples = [], {}
    with paths["poses"].open(encoding="utf8") as stream:
        for i, line in enumerate(stream):
            obs = group.pop(i, [])
            video = json.loads(line)
            tracks = video["tracks"]
            require(len(tracks) == len(obs), "Row count")
            if not obs:
                continue
            j = video["scan_index"]
            require(j >= 0 and int(frames[i]["rgb_ns"]) == video["rgb_ns"]
                    and int(frames[i]["scan_index"]) == j, "Scan or frame alignment")
            clusters = geom.clusters(raw[j], valid[j])
            boxes = np.array([p["box"] for p in tracks])
            old, new = match(boxes, clusters), match(boxes, clusters, shift)
            if i in (peak-1, peak):
                with (rgb/"images.bin").open("rb") as f:
                    f.seek(int(frames[i]["offset"]))
                    im = cv2.imdecode(np.frombuffer(f.read(int(frames[i]["size"])), np.uint8), cv2.IMREAD_COLOR)
                jump_panels.append(draw(im, tracks, clusters, new, shift, geom, raw[j],
                                        f"Corrected   |   Frame {i}   |   ID {target}   |   Largest jump"))
            used = set()
            for p, r, a, b in zip(tracks, obs, old, new):
                require(int(r["track_id"]) == p["track_id"] and int(r["scan"]) == j
                        and (a[0], b[0]) == (r["C_status"], r["status"]), "Status mismatch")
                if b[0] == "accepted":
                    require(b[1] not in used and int(r["beam"]) == clusters[b[1], 2], "Cluster mismatch")
                    used.add(b[1])
                if a[0] == b[0] == "accepted":
                    if a[1] != b[1]:
                        counts["changed_cluster"] += 1
                        continue
                    counts["same_cluster"] += 1
                    pts = np.array([pt for pt, ok in zip(p["keypoints"][15:17], p["mask"][15:17]) if ok])
                    if pts.size:
                        uv = clusters[b[1], 6:].reshape(2, 2)
                        distances = [np.linalg.norm(pts - point - [0, d], axis=1).min()
                                     for point in uv for d in (0, shift)]
                        require(abs(distances[1]-float(r["ankle_error_px"])) < .001, "Ankle mismatch")
                        errors.append(distances)
                elif b[0] == "accepted":
                    counts["gained"] += 1
                elif a[0] == "accepted":
                    counts["lost"] += 1
            if len(tracks) <= 5 and used:
                for kind, rule in [
                    ("Added", lambda a, b: a[0] != "accepted" and b[0] == "accepted"),
                    ("Lost", lambda a, b: a[0] == "accepted" and b[0] != "accepted"),
                    ("Ambiguous", lambda a, b: b[0] == "ambiguous")]:
                    if kind in examples or any(ex[0] == i for ex in examples.values()):
                        continue
                    for p, a, b in zip(tracks, old, new):
                        x, y, X, Y = p["box"]
                        if rule(a, b) and 170 < Y-y and 12 < x < X < 628 and 20 < y and Y < 345 and any(p["mask"][15:17]):
                            examples[kind] = (i, p["track_id"], tracks, clusters, old, new, j)
                            break
    require(not group and i+1 == len(frames) == s["camera_frames"], "Missing frames")
    for version, key in [("C", "lost"), ("corrected", "gained")]:
        require(counts[key]+counts["same_cluster"]+counts["changed_cluster"]
                == s["association"][version]["accepted"], "Count mismatch")
    require(len(examples) == 3, "Missing example")
    panels = []
    with (rgb/"images.bin").open("rb") as f:
        for kind in ("Added", "Lost", "Ambiguous"):
            i, tid, tracks, clusters, old, new, j = examples[kind]
            f.seek(int(frames[i]["offset"]))
            im = cv2.imdecode(np.frombuffer(f.read(int(frames[i]["size"])), np.uint8), cv2.IMREAD_COLOR)
            label = f"Frame {i}   |   ID {tid}   |   {kind}"
            panels.append(np.hstack([draw(im, tracks, clusters, choices, d, geom, raw[j], name+"     "+label)
                                     for name, choices, d in [("C / original", old, 0), ("Corrected", new, shift)]]))
    panels.append(np.hstack(jump_panels))
    sheet = cv2.copyMakeBorder(np.vstack(panels), 0, 38, 0, 0, cv2.BORDER_CONSTANT, value=(39, 32, 24))
    cv2.putText(sheet, "Green: accepted    Orange: ambiguous    Gray: other    Yellow: scan    White: floor    Blue: ankles",
                (16, sheet.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, .60, (255, 255, 255), 1, cv2.LINE_AA)
    require(cv2.imwrite(str(run/"associations.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]), "Image write")
    result = dict(counts=counts, same_with_ankles=len(errors),
                  median_distance_to_ankle_px=dict(zip(["spot_C", "spot_corrected", "floor_C", "floor_corrected"],
                                                        np.median(errors, axis=0).tolist())),
                  examples={key: [v[0], v[1]] for key, v in examples.items()},
                  largest_jump=dict(metres=jump, frame=peak, track_id=target),
                  report_script=checksum(Path(__file__)), sheet=checksum(run/"associations.jpg"))
    write_json(run/"paired_check.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    analyze(parser.parse_args().run)
