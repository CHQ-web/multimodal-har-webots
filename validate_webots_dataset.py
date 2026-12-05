"""Structural QA and annotated previews for captured Webots sequences."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/simulation"
CASE_ORDER = ["walking", "standing", "sitting", "crossing", "occlusion", "missing_lidar"]


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bbox_iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / max(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter, 1e-9)


def validate(folder):
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    frames, beams = meta["frames"], meta["lidar_resolution"]
    width, height = meta["width"], meta["height"]
    actors = {a["id"]: a for a in meta["actors"]}
    expected_frames = set(range(1, frames + 1))
    expected_pairs = {(frame, actor) for frame in expected_frames for actor in actors}
    gt = read_rows(folder / "ground_truth.csv")
    lidar = read_rows(folder / "lidar.csv")
    joints = read_rows(folder / "joints_gt.csv")
    gt_index = {(int(r["frame"]), r["person_id"]): r for r in gt}
    require(len(gt) == len(gt_index) == len(expected_pairs) and set(gt_index) == expected_pairs, "Invalid actor/frame labels")
    require(len(lidar) == frames * beams, "Incorrect LiDAR beam row count")
    require(len(joints) == 17 * len(expected_pairs), "Incorrect joint row count")

    point_counts = defaultdict(int)
    beam_ids = defaultdict(set)
    for row in lidar:
        frame, beam = int(row["frame"]), int(row["beam"])
        require(frame in expected_frames and 0 <= beam < beams, "Invalid scan index")
        require(beam not in beam_ids[frame], "Duplicate scan beam")
        beam_ids[frame].add(beam)
        require(np.isclose(float(row["timestamp"]), frame / meta["fps"]), "LiDAR timestamp mismatch")
        if int(row["valid"]):
            xyz = np.array([float(row[k]) for k in ("x", "y", "z")])
            require(np.isfinite(xyz).all() and np.isclose(np.linalg.norm(xyz), float(row["distance"])), "Invalid LiDAR range")
            point_counts[frame] += 1
        else:
            require(not any(row[k] for k in ("distance", "x", "y", "z")), "Missing beam with invented coordinates")
    require(set(beam_ids) == expected_frames and all(len(v) == beams for v in beam_ids.values()), "Missing scan beams")
    require(all(point_counts[f] == 0 for f in meta["dropout"]["full_scan_frames"]), "Planned scan dropout absent")

    joint_index = defaultdict(dict)
    for row in joints:
        key = (int(row["frame"]), row["person_id"])
        jid = int(row["joint_id"])
        require(key in expected_pairs and jid not in joint_index[key], "Invalid or duplicate joint index")
        joint_index[key][jid] = row
        require(np.isclose(float(row["timestamp"]), key[0] / meta["fps"]), "Joint timestamp mismatch")
        if jid < 5:
            require(row["annotation_status"] == "unsupported_face_landmark" and not row["u"] and int(row["visibility"]) == 0,
                    "Unsupported facial landmark was incorrectly filled")
        else:
            require(all(np.isfinite(float(row[k])) for k in ("world_x", "world_y", "world_z")), "Missing body landmark")
    require(all(set(joint_index[k]) == set(range(17)) for k in expected_pairs), "Missing joint slots")

    visible_frames = defaultdict(int)
    visible_pixels = defaultdict(list)
    intersection_ious = []
    for frame in sorted(expected_frames):
        rgb_path = folder / "rgb" / f"{frame:04d}.png"
        mask_path = folder / "masks" / f"{frame:04d}.png"
        image = cv2.imread(str(rgb_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        require(image is not None and image.shape == (height, width, 3), f"Invalid RGB image {frame}")
        require(mask is not None and mask.shape == (height, width), f"Invalid mask {frame}")
        require(np.isin(np.unique(mask), [0] + [a["mask_id"] for a in actors.values()]).all(), "Unknown mask actor ID")
        boxes = []
        for person, actor in actors.items():
            row = gt_index[(frame, person)]
            require(np.isclose(float(row["timestamp"]), frame / meta["fps"]), "GT timestamp mismatch")
            require(row["activity"] == actor["activity"] and int(row["label"]) == actor["label"], "Incorrect activity label")
            own = mask == actor["mask_id"]
            ys, xs = np.nonzero(own)
            require(len(xs) == int(row["visible_pixels"]) and bool(len(xs)) == bool(int(row["visible"])), "Visibility/mask mismatch")
            visible_pixels[person].append(len(xs))
            if len(xs):
                actual = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                recorded = [int(row[k]) for k in ("x1", "y1", "x2", "y2")]
                require(actual == recorded, "Bounding box does not match instance mask")
                boxes.append(np.array(actual))
                visible_frames[person] += 1
            else:
                require(not any(row[k] for k in ("x1", "y1", "x2", "y2")), "Invisible actor has a visible box")
            for jid, joint in joint_index[(frame, person)].items():
                if int(joint["visibility"]) == 2:
                    u, v = float(joint["u"]), float(joint["v"])
                    require(0 <= u < width and 0 <= v < height, "Visible joint outside image")
                    px, py = int(u), int(v)
                    require(own[max(0, py-3):min(height, py+4), max(0, px-3):min(width, px+4)].any(), "Joint visibility proxy mismatch")
        if len(boxes) == 2:
            intersection_ious.append(bbox_iou(*boxes))

    require(all(visible_frames[a] > 0 for a in actors), "Actor never visible")
    require(len(list((folder / "rgb").glob("*.png"))) == len(list((folder / "masks").glob("*.png"))) == frames,
            "Unexpected number of image or mask files")
    cap = cv2.VideoCapture(str(folder / "video.mp4"))
    require(cap.isOpened() and np.isclose(cap.get(cv2.CAP_PROP_FPS), meta["fps"]), "Invalid video or FPS")
    decoded = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        require(image.shape == (height, width, 3), "Video frame resolution mismatch")
        decoded += 1
    cap.release()
    require(decoded == frames, "Incorrect decoded frame count")

    report = {
        "scene": meta["scene"], "case": meta["case"], "split": meta["split"],
        "status": "structural_QA_pass", "frames": frames, "actor_frames": len(gt),
        "actor_visible_frames": dict(visible_frames), "lidar_rows": len(lidar),
        "valid_lidar_returns": sum(point_counts.values()),
        "missing_scan_frames": sorted(f for f in expected_frames if point_counts[f] == 0),
        "body_joint_rows": 12 * len(gt), "unsupported_face_joint_rows": 5 * len(gt),
        "max_visible_box_iou": max(intersection_ious, default=None),
        "visibility_pixel_range": {a: [min(v), max(v)] for a, v in visible_pixels.items()},
        "note": "Visible boxes from instance masks; body joint anchors and own-mask visibility are proxies; not human-reviewed COCO pose GT.",
    }
    (folder / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    preview_frame = {"walking": 32, "standing": 50, "sitting": 50, "crossing": 56,
                     "occlusion": 60, "missing_lidar": 45}.get(meta["case"], 50)
    preview_frame = min(preview_frame, frames)
    preview = cv2.imread(str(folder / "rgb" / f"{preview_frame:04d}.png"))
    for person in actors:
        row = gt_index[(preview_frame, person)]
        if not int(row["visible"]):
            continue
        x1, y1, x2, y2 = [int(row[k]) for k in ("x1", "y1", "x2", "y2")]
        color = (65, 230, 80) if person == "P001" else (0, 190, 255)
        cv2.rectangle(preview, (x1, y1), (x2 - 1, y2 - 1), color, 3)
        cv2.putText(preview, f'{person}: {row["activity"]}', (x1, max(22, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
        for joint in joint_index[(preview_frame, person)].values():
            if int(joint["visibility"]) == 2:
                cv2.circle(preview, (int(float(joint["u"])), int(float(joint["v"]))), 5, color, -1)
    tile = np.full((310, 480, 3), 245, dtype=np.uint8)
    tile[:270] = cv2.resize(preview, (480, 270), interpolation=cv2.INTER_AREA)
    cv2.putText(tile, f'{meta["case"].replace("_", " ").title()} | frame {preview_frame}', (10, 286),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(tile, f'LiDAR returns: {point_counts[preview_frame]}/{beams}', (10, 303),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (70, 70, 70), 1, cv2.LINE_AA)
    return report, tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="pilot")
    args = parser.parse_args()
    all_reports, tiles = [], {}
    for folder in sorted(DATA.glob(f"webots_{args.split}_*")):
        if not (folder / "capture_summary.json").is_file():
            continue
        report, tile = validate(folder)
        all_reports.append(report)
        tiles.setdefault(report["case"], tile)
        print(json.dumps(report), flush=True)

    if not all_reports:
        raise RuntimeError("No completed capture for this split")
    (DATA / f"{args.split}_qa_report.json").write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    if all(case in tiles for case in CASE_ORDER):
        collage = np.vstack([np.hstack([tiles[case] for case in CASE_ORDER[:3]]),
                              np.hstack([tiles[case] for case in CASE_ORDER[3:]])])
        cv2.imwrite(str(DATA / f"{args.split}_dataset_preview.png"), collage)
    print(f"Validated {len(all_reports)} sequences, {sum(x['frames'] for x in all_reports)} frames", flush=True)


if __name__ == "__main__":
    main()
