"""Capture synchronized RGB, 2D LiDAR and simulator-only annotations."""

from controller import Supervisor

import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import traceback

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[3]

# COCO-style body landmarks from the Pedestrian PROTO hinge anchors. The
# first five facial landmarks have no accurate corresponding model anchors.
# Do not manufacture them: emit missing/unsupported annotations explicitly.
JOINTS = [
    ("nose", None, None), ("left_eye", None, None), ("right_eye", None, None),
    ("left_ear", None, None), ("right_ear", None, None),
    ("left_shoulder", "root", (-0.01, 0.28, 0.19)),
    ("right_shoulder", "root", (-0.01, -0.28, 0.19)),
    ("left_elbow", "LEFT_UPPER_ARM", (-0.04, 0.25, -0.09)),
    ("right_elbow", "RIGHT_UPPER_ARM", (-0.04, -0.25, -0.09)),
    ("left_wrist", "LEFT_LOWER_ARM", (-0.035, 0.25, -0.37)),
    ("right_wrist", "RIGHT_LOWER_ARM", (-0.035, -0.25, -0.37)),
    ("left_hip", "root", (-0.04, 0.17, -0.30)),
    ("right_hip", "root", (-0.04, -0.17, -0.30)),
    ("left_knee", "LEFT_UPPER_LEG", (-0.03, 0.17, -0.76)),
    ("right_knee", "RIGHT_UPPER_LEG", (-0.03, -0.17, -0.76)),
    ("left_ankle", "LEFT_LOWER_LEG", (-0.092, 0.17, -1.165)),
    ("right_ankle", "RIGHT_LOWER_LEG", (-0.092, -0.17, -1.165)),
]


def transform(node, point):
    rotation = np.asarray(node.getOrientation()).reshape(3, 3)
    return rotation @ np.asarray(point) + np.asarray(node.getPosition())


def write_csv(file, fields):
    writer = csv.writer(file)
    writer.writerow(fields)
    return writer


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def capture(robot):
    scene_name = sys.argv[1]
    config_path = ROOT / "webots/scenarios" / f"{scene_name}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    out = ROOT / "data/simulation" / scene_name
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite captured sequence: {out}")
    rgb_dir, mask_dir = out / "rgb", out / "masks"
    rgb_dir.mkdir(parents=True)
    mask_dir.mkdir()

    period = int(1000 / config["fps"])
    frames = int(config["frames"])
    camera = robot.getDevice("camera")
    lidar = robot.getDevice("lidar")
    camera.enable(period)
    camera.recognitionEnable(period)
    camera.enableRecognitionSegmentation()
    lidar.enable(period)
    lidar.enablePointCloud()
    camera_node = robot.getFromDef("RGB_CAMERA")
    lidar_node = robot.getFromDef("LASER")
    width, height = camera.getWidth(), camera.getHeight()
    focal = width / (2 * math.tan(camera.getFov() / 2))
    tc = np.asarray(camera_node.getPosition())
    rc = np.asarray(camera_node.getOrientation()).reshape(3, 3)
    beams = int(config["lidar_beams"])
    rng = random.Random(config["seed"])
    full_drop = set(config["dropout"]["full_scan_frames"])
    actors = []
    for spec in config["actors"]:
        node = robot.getFromDef(spec["def"])
        if node is None:
            raise RuntimeError(f'Missing actor {spec["def"]}')
        parts = {"root": node}
        for name in {name for _, name, _ in JOINTS if name not in (None, "root")}:
            part = node.getFromProtoDef(name)
            if part is None:
                raise RuntimeError(f'Missing model part {name} for {spec["id"]}')
            parts[name] = part
        actors.append((spec, node, parts))

    metadata = {
        "scene": scene_name, "case": config["case"], "split": config["split"],
        "seed": config["seed"], "fps": config["fps"], "width": width, "height": height,
        "camera_fov": camera.getFov(), "camera_position": tc.tolist(),
        "camera_rotation_matrix": rc.reshape(-1).tolist(),
        "lidar_position": lidar_node.getPosition(), "lidar_rotation_matrix": lidar_node.getOrientation(),
        "lidar_resolution": beams, "frames": frames, "actors": config["actors"],
        "motion_family": config["motion_family"], "dropout": config["dropout"],
        "mask_schema": "pixel value 0 background; P001=1, P002=2; visible-only image boxes are exclusive at x2/y2",
        "joint_schema": "12 articulated model anchor proxies; facial joints unannotated; visibility is own-mask proximity, not self-occlusion ground truth",
        "status": "pilot" if config["split"] == "pilot" else "candidate_dataset_requires_QA",
        "scenario_config_sha256": sha256(config_path),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), config["fps"], (width, height))
    if not writer.isOpened():
        raise RuntimeError("Could not open RGB video writer")

    sampled = 0
    visible_actor_frames = 0
    valid_returns = 0

    try:
        with (out / "lidar.csv").open("w", newline="", encoding="utf-8") as lf, (
            out / "ground_truth.csv"
        ).open("w", newline="", encoding="utf-8") as gf, (
            out / "joints_gt.csv"
        ).open("w", newline="", encoding="utf-8") as jf:
            lw = write_csv(lf, ["frame", "timestamp", "beam", "distance", "x", "y", "z", "valid"])
            gw = write_csv(gf, ["frame", "timestamp", "person_id", "activity", "label", "x", "y", "z",
                                 "x1", "y1", "x2", "y2", "visible_pixels", "visible"])
            jw = write_csv(jf, ["frame", "timestamp", "person_id", "joint_id", "joint_name",
                                 "world_x", "world_y", "world_z", "u", "v", "visibility", "annotation_status"])

            for frame in range(1, frames + 1):
                if robot.step(period) == -1:
                    raise RuntimeError("Simulation stopped before completing sequence")
                timestamp = robot.getTime()
                sampled += 1

                rgb = cv2.cvtColor(np.frombuffer(camera.getImage(), dtype=np.uint8).reshape(height, width, 4),
                                   cv2.COLOR_BGRA2BGR)
                if not cv2.imwrite(str(rgb_dir / f"{frame:04d}.png"), rgb):
                    raise RuntimeError("RGB frame save failed")
                writer.write(rgb)

                # Exact actor instance masks derived from the simulator's segmentation pass.
                seg = np.frombuffer(camera.getRecognitionSegmentationImage(), dtype=np.uint8).reshape(height, width, 4)
                mask = np.zeros((height, width), dtype=np.uint8)
                for spec, _, _ in actors:
                    target_bgr = np.array(spec["shirt_rgb"][::-1], dtype=np.int16)
                    # Small quantization tolerance for the Webots RGB code.
                    own = np.max(np.abs(seg[:, :, :3].astype(np.int16) - target_bgr), axis=2) <= 2
                    mask[own] = spec["mask_id"]
                if not cv2.imwrite(str(mask_dir / f"{frame:04d}.png"), mask):
                    raise RuntimeError("Instance mask save failed")

                # One observed point per beam. Dropouts keep beam indices and mark valid=0.
                point_cloud = lidar.getPointCloud()
                if len(point_cloud) != beams:
                    raise RuntimeError(f"Expected {beams} scan points, got {len(point_cloud)}")
                for beam, point in enumerate(point_cloud):
                    xyz = np.array([point.x, point.y, point.z], dtype=float)
                    valid = np.isfinite(xyz).all() and frame not in full_drop
                    if valid and rng.random() < config["dropout"]["random_probability"]:
                        valid = False
                    if valid:
                        distance = float(np.linalg.norm(xyz))
                        noise = config["dropout"]["range_noise_std_m"]
                        if noise and distance > 0:
                            measured = max(0.05, distance + rng.gauss(0, noise))
                            xyz *= measured / distance
                            distance = measured
                        valid_returns += 1
                        lw.writerow([frame, timestamp, beam, distance, *xyz, 1])
                    else:
                        lw.writerow([frame, timestamp, beam, "", "", "", "", 0])

                for spec, node, parts in actors:
                    own = mask == spec["mask_id"]
                    ys, xs = np.nonzero(own)
                    visible = int(len(xs) > 0)
                    visible_actor_frames += visible
                    box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if visible else ["", "", "", ""]
                    gw.writerow([frame, timestamp, spec["id"], spec["activity"], spec["label"], *node.getPosition(),
                                 *box, len(xs), visible])

                    for jid, (joint_name, part_name, local) in enumerate(JOINTS):
                        if part_name is None:
                            jw.writerow([frame, timestamp, spec["id"], jid, joint_name,
                                         "", "", "", "", "", 0, "unsupported_face_landmark"])
                            continue
                        world = transform(parts[part_name], local)
                        xyz = rc.T @ (world - tc)
                        if xyz[0] <= 0.05:
                            jw.writerow([frame, timestamp, spec["id"], jid, joint_name, *world, "", "", 0, "outside_image"])
                            continue
                        u = (width - 1) / 2 - focal * xyz[1] / xyz[0]
                        v = (height - 1) / 2 - focal * xyz[2] / xyz[0]
                        if not (0 <= u < width and 0 <= v < height):
                            visibility, status = 0, "outside_image"
                        else:
                            px, py = int(u), int(v)
                            near = own[max(0, py - 3):min(height, py + 4), max(0, px - 3):min(width, px + 4)]
                            visibility = 2 if near.any() else 1
                            status = "own_mask_nearby" if visibility == 2 else "own_mask_absent"
                        jw.writerow([frame, timestamp, spec["id"], jid, joint_name, *world, u, v, visibility, status])

                if frame == 1 or frame % 25 == 0:
                    print(f"{scene_name}: frame {frame}/{frames} | visible actor frames {visible_actor_frames}", flush=True)
    finally:
        writer.release()

    if sampled != frames or visible_actor_frames == 0:
        raise RuntimeError(f"Incomplete capture or no verified actor masks: {sampled}, {visible_actor_frames}")
    summary = {
        "scene": scene_name, "split": config["split"], "frames": sampled,
        "actors": len(actors), "visible_actor_frames": visible_actor_frames,
        "lidar_rows": sampled * beams, "valid_lidar_returns": valid_returns,
        "sha256": {name: sha256(out / name) for name in ("metadata.json", "video.mp4", "lidar.csv", "ground_truth.csv", "joints_gt.csv")},
    }
    (out / "capture_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


robot = Supervisor()
try:
    capture(robot)
except Exception:
    traceback.print_exc()
    robot.simulationQuit(1)
else:
    robot.simulationQuit(0)
