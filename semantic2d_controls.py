"""Score frozen Semantic2D projections on separately marked floor contacts.

The laser samples a vertical structure above its foot. This is a geometric
proxy check, not a measurement of the laser spot in the image.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess

import cv2
import numpy as np

from real_data import BASE, checksum, write_json
from semantic2d_calibration import inside, lens_table, project, read, transform_to_root


HERE = Path(__file__).resolve().parent
LABELS = HERE / "semantic2d_floor_controls.csv"
CONTROL_HASH = "204732c430ad55fd89638ad3d2b0b2b1e9f9a5bb9c7cc5ffa2187913d387003f"
MODEL_HASH = "830246905f081393187139128598a666aeb08089a0f2c3bee9ffe10a3371bd8e"
PAIR_HASH = "8f9b97c1dfd078b6158b4011a0533db3971c9fe1605fd7fcf1d0dffeda739a2e"
HEIGHT = 0.3475  # metres, nominal Jackal wheel radius + laser z - wheel centre z
REVIEW_ID = 14
REVIEW_PIXEL = (218, 261)


def rows(path):
    with path.open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def metrics(uv, reference, width=640, height=360):
    delta = uv - reference
    d = np.linalg.norm(delta, axis=1)
    if not len(d) or not np.isfinite(d).all():
        raise ValueError("Missing projection. Do not silently remove failed controls.")
    return dict(n=len(d), in_image=int(inside(uv, width, height).sum()),
                signed_mean_du_dv_px=delta.mean(axis=0).tolist(),
                mae_u_v_px=np.abs(delta).mean(axis=0).tolist(),
                median_px=float(np.median(d)), p95_px=float(np.percentile(d, 95)),
                rmse_px=float(np.sqrt(np.mean(d**2))), max_px=float(d.max()),
                within_5px=int((d <= 5).sum()), within_10px=int((d <= 10).sum()))


def controls(labels, pairs, scan, split, stride, raw, valid):
    seen = set()
    points, reference, scans = [], [], []
    for row in labels:
        i, k, u, v = [int(row[key]) for key in ("frame", "beam", "u", "v")]
        if not (split <= i < len(pairs) and i % stride and 0 <= k < scan["beams"]):
            raise ValueError(f"Invalid or previously sampled frame/beam: {i}/{k}")
        pair = pairs[i]
        j = int(pair["scan_index"])
        if (int(pair["rgb_index"]) != i or pair["low_motion"] != "1"
                or not 0 <= j < len(raw) or not valid[j, k]
                or not scan["range_min"] <= raw[j, k] < scan["range_max"]):
            raise ValueError(f"Invalid pair or return: {i}/{k}")
        if (i, k) in seen or not (0 <= u < 640 and 0 <= v < 360):
            raise ValueError(f"Duplicate control or invalid pixel: {i}/{k}")
        seen.add((i, k))
        theta = scan["angle_min"] + k * scan["angle_increment"]
        points.append([raw[j, k] * np.cos(theta), raw[j, k] * np.sin(theta), -HEIGHT])
        reference.append([u, v])
        scans.append(j)
    return np.array(points), np.array(reference), scans


def evaluate(model, labels, xyz, reference):
    K = np.array(model["raw_intrinsics"]["K"]).reshape(3, 3)
    D = np.array(model["raw_intrinsics"]["D"])
    T = np.array(model["T_camera_from_laser"])
    alt = model["exploratory_model"]
    C = np.array(alt["T_camera_from_laser"])
    lens = lens_table([0, 0, *alt["inverse_radial_coeffs"]])
    variants = dict(A=project(xyz, T, K, D), B=project(xyz, T, K), C=project(xyz, C, K, lens))
    ids = np.array([int(r["frame"]) for r in labels])
    names = [r["landmark"] for r in labels]
    report = dict(status="floor_contact_proxy_only", verified_for_fusion=False,
                  sequence=model["sequence"], n_frames=len(set(ids)), n_controls=len(labels),
                  named_features=len(set(names)), height_m=HEIGHT, labels_sha256=CONTROL_HASH,
                  model_sha256=MODEL_HASH, pairs_sha256=PAIR_HASH,
                  error_definition="projected floor contact minus marked pixel; all controls included",
                  models={k: metrics(v, reference) for k, v in variants.items()})
    first = np.unique(names, return_index=True)[1]
    report["first_observation_per_name"] = {
        k: metrics(v[first], reference[first]) for k, v in variants.items()}
    # The initial annotation hit the left door trim instead of the inner orange corner.
    # This review happened AFTER inspecting residuals. Never replace the blind scores.
    idx = REVIEW_ID - 1
    assert ids[idx] == 11183 and tuple(reference[idx]) == (181, 261)
    reviewed = reference.copy()
    reviewed[idx] = REVIEW_PIXEL
    report["posthoc_review"] = dict(
        id=REVIEW_ID, frame=int(ids[idx]), original=reference[idx].tolist(),
        revised=reviewed[idx].tolist(), reason="side door trim vs orange inside corner",
        independent=False, models={k: metrics(v, reviewed) for k, v in variants.items()})
    report["candidate_height_sensitivity"] = {}
    for shift in (-.02, .02):
        pred = project(xyz - [0, 0, shift], C, K, lens)
        report["candidate_height_sensitivity"][f"{HEIGHT+shift:.4f}"] = metrics(pred, reference)
    return report, variants


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed writing {path}")


def render(out, labels, xyz, reference, scans, variants):
    frames = np.array([int(r["frame"]) for r in labels])
    folder = out / "overlays"
    folder.mkdir(exist_ok=True)
    cuts = []
    with (out / "errors.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["id", "frame", "scan", "beam", "landmark", "range_m", "ref_u", "ref_v",
                         *[f"{m}_{f}" for m in variants for f in ("u", "v", "du", "dv", "error_px")]])
        for n, row in enumerate(labels):
            values = []
            for pred in variants.values():
                delta = pred[n] - reference[n]
                values.extend([*pred[n], *delta, np.linalg.norm(delta)])
            writer.writerow([n+1, frames[n], scans[n], row["beam"], row["landmark"],
                             np.linalg.norm(xyz[n, :2]), *reference[n], *values])
    for frame in np.unique(frames):
        im = cv2.imread(str(out / "frames" / f"{frame}.jpg"))
        if im is None or im.shape != (360, 640, 3):
            raise ValueError(f"Invalid image at {frame}")
        card = cv2.resize(im, (1280, 720), interpolation=cv2.INTER_CUBIC)
        for n in np.where(frames == frame)[0]:
            pos = tuple(2 * reference[n])
            for key, color in (("B", (40, 165, 255)), ("C", (160, 255, 68))):
                target = tuple(np.rint(variants[key][n]*2).astype(int))
                cv2.line(card, pos, target, color, 2, cv2.LINE_AA)
                cv2.circle(card, target, 5, color, -1, cv2.LINE_AA)
            cv2.drawMarker(card, pos, (0, 0, 0), cv2.MARKER_CROSS, 22, 5)
            cv2.drawMarker(card, pos, (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
            for color, width in [((0, 0, 0), 4), ((255, 255, 255), 2)]:
                cv2.putText(card, str(n+1), (pos[0]-10, pos[1]+39), 0, .72, color, width, cv2.LINE_AA)
        header = np.full((54, 1280, 3), (40, 29, 22), np.uint8)
        for x, title, color in [(18, f"RGB {frame}", (255, 255, 255)),
                                (230, "+  Marked foot", (255, 255, 255)),
                                (520, "B   TF pinhole", (40, 165, 255)),
                                (840, "C   Candidate", (160, 255, 68))]:
            cv2.putText(header, title, (x, 35), 0, .85, color, 2, cv2.LINE_AA)
        save_image(folder / f"{frame:06d}.png", np.vstack([header, card]))
        if frame == 11183:
            review = cv2.resize(im, (1280, 720), interpolation=cv2.INTER_CUBIC)
            header[:] = (40, 29, 22)
            for xy, color, x, name in [
                (reference[REVIEW_ID-1], (40, 165, 255), 20, "14   Original: door trim"),
                (np.array(REVIEW_PIXEL), (160, 255, 68), 600, "Post-hoc review: wall corner")]:
                cv2.drawMarker(review, tuple(2*xy), color, cv2.MARKER_CROSS, 23, 2)
                cv2.putText(header, name, (x, 35), 0, .85, color, 2, cv2.LINE_AA)
            save_image(out / "review_14.png", np.vstack([header, review]))
        if frame in (8145, 9969, 11295, 12479, 13195, 13495):
            cuts.append(np.vstack([header, card[240:660]]))
    sheet = np.vstack([np.hstack(cuts[i:i+2]) for i in range(0, len(cuts), 2)])
    save_image(out / "comparison.png", cv2.resize(sheet, (1792, 996), interpolation=cv2.INTER_AREA))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--ros-python", type=Path)
    parser.add_argument("--verify", action="store_true", help="Recompute scores and compare files")
    args = parser.parse_args()
    root = args.root
    src = root / "processed/jrdb_alternative_pilot_v1/semantic2d"
    meta = root / "processed/semantic2d_calibration_v1/sensors.json"
    prev = root / "results/semantic2d_calibration_v1"
    out = root / "results/semantic2d_controls_v1"
    model_path, pairs_path = prev / "summary.json", prev / "pairs_scan_end.csv"
    if (hashlib.sha256(LABELS.read_text(encoding="utf8").encode()).hexdigest() != CONTROL_HASH
            or checksum(model_path) != MODEL_HASH or checksum(pairs_path) != PAIR_HASH):
        raise ValueError("Frozen controls, pairing or v1 calibration changed. Use a new experiment version.")
    model, sensors = read(model_path), read(meta)
    bag = src / (model["sequence"] + ".bag")
    for f in (bag, src / "scans.npz"):
        if checksum(f) != model["source_hashes"][f.name]:
            raise ValueError("Changed source " + f.name)
    laser, path = transform_to_root(sensors["tf_static"], model["scan"]["frame"])
    if (path[-1] != "base_link" or not np.allclose(laser[2], [0, 0, 1, .284])
            or sensors["stride"] != 10 or sensors["scan"] != model["scan"]):
        raise ValueError("Laser height, orientation, scan metadata or original sample stride changed")
    labels = rows(LABELS)
    with np.load(src / "scans.npz") as z:
        xyz, ref, scans = controls(labels, rows(pairs_path), model["scan"],
                                    model["vertical_lines"]["first_frame_second_block"],
                                    sensors["stride"], z["raw"], z["valid"])
    report, pred = evaluate(model, labels, xyz, ref)
    if args.verify:
        for name, h in read(out / "receipt.json").items():
            if checksum(out / name) != h:
                raise ValueError("Changed output " + name)
        if read(out / "summary.json") != report:
            raise ValueError("Scores differ")
        print("PASS: integrity and recalculated proxy scores only")
    else:
        ros = args.ros_python or root / "tools/ros/Scripts/python.exe"
        subprocess.run([str(ros), "-B", str(HERE / "semantic2d_control_frames.py"), str(bag),
                        str(meta), str(LABELS), str(pairs_path), str(out / "frames")], check=True)
        render(out, labels, xyz, ref, scans, pred)
        write_json(out / "summary.json", report)
        files = [out / n for n in ("summary.json", "comparison.png", "review_14.png",
                                    "errors.csv", "frames/hashes.json")]
        for i in sorted({int(r["frame"]) for r in labels}):
            files.extend([out / "frames" / f"{i}.jpg", out / "overlays" / f"{i:06d}.png"])
        write_json(out / "receipt.json", {str(f.relative_to(out)): checksum(f) for f in files})
    print(report["n_frames"], "frames,", report["n_controls"], "control observations")
    for name, values in report["models"].items():
        print(name, values)
    print(out)


if __name__ == "__main__":
    main()
