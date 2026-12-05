"""Generate reproducible Webots worlds and scenario manifests.

The first six runs are explicitly pilots. Use separate layouts and motion
sequences for future train/validation/test batches; never split a video by frame.
"""

import argparse
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parent
WEBOTS = ROOT / "webots"
CASES = ("walking", "standing", "sitting", "crossing", "occlusion", "missing_lidar")
SPLITS = {"pilot": 0, "train": 1, "validation": 2, "test": 3}
BASE = "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/"


def actor(number, activity, x, y, shirt, *, direction=1, speed=0.85, path_length=4.4):
    return {
        "id": f"P{number:03d}", "def": f"PERSON{number}", "mask_id": number,
        "activity": activity, "label": {"Walking": 0, "Standing": 1, "Sitting": 2}[activity],
        "position": [x, y, 0.81 if activity == "Sitting" else 1.27],
        "yaw": 0 if direction == 1 else 3.141592653589793,
        "shirt_rgb": shirt,
        "speed": speed if activity == "Walking" else 0,
        "target": [x + direction * path_length, y] if activity == "Walking" else None,
    }


def make_case(case, split, replicate, frames):
    k = SPLITS[split]
    seed = 20261201 + k * 10000 + CASES.index(case) * 100 + replicate
    shift = 0.14 * k + 0.07 * (replicate - 1)
    speed = 0.85 + 0.07 * k + 0.03 * (replicate - 1)
    color1 = [51 + k * 15, 102, 204 - 15 * k]
    color2 = [204, 76 + k * 15, 51]
    name = f"webots_{split}_{case}_{replicate:03d}"
    objects = []
    actors = [actor(1, "Walking", -2.0, shift, color1, speed=speed, path_length=max(4.4, speed * frames / 25 + 0.1))]
    dropout = {"random_probability": 0.0, "full_scan_frames": [], "range_noise_std_m": 0.0}

    if case == "standing":
        actors = [actor(1, "Standing", -0.2, shift, color1)]
    elif case == "sitting":
        actors = [actor(1, "Sitting", 0.0, shift, color1)]
        objects = [
            ((-0.12, shift, 0.435), (0.52, 0.55, 0.08), (0.30, 0.26, 0.20)),
            ((-0.38, shift, 0.72), (0.07, 0.55, 0.52), (0.30, 0.26, 0.20)),
        ]
        for x in (-0.32, 0.08):
            for y in (-0.21, 0.21):
                objects.append(((x, shift + y, 0.20), (0.065, 0.065, 0.40), (0.28, 0.23, 0.18)))
    elif case == "crossing":
        actors = [
            actor(1, "Walking", -2.0, shift, color1, speed=speed, path_length=max(4.4, speed * frames / 25 + 0.1)),
            actor(2, "Walking", 2.0, shift + 0.72, color2, direction=-1,
                  speed=speed + 0.08, path_length=max(4.4, (speed + 0.08) * frames / 25 + 0.1)),
        ]
    elif case == "occlusion":
        objects = [((0.0, shift - 0.9, 0.55), (0.9, 0.4, 1.10), (0.38, 0.38, 0.40))]
    elif case == "missing_lidar":
        dropout = {
            "random_probability": 0.25,
            "full_scan_frames": list(range(max(1, frames * 35 // 100), max(2, frames * 55 // 100 + 1))),
            "range_noise_std_m": 0.015,
        }

    # Layout and viewing distance differ across split families. These are
    # planned candidates, not previously validated training/test datasets.
    room = [10 + 0.5 * k, 12 + 0.6 * k]
    camera_position = [0, -5.0 - 0.18 * k, 1.2 + 0.04 * k]
    lidar_position = [1.0 - 0.12 * k, -4.8 - 0.18 * k, 0.75 + 0.05 * k]
    if k:
        layout_rng = random.Random(20261201 + k * 10000 + replicate)
        motion_rng = random.Random(seed)
        room = [room[0] + layout_rng.uniform(0, 0.35), room[1] + layout_rng.uniform(0, 0.4)]
        camera_position[0] = layout_rng.uniform(-0.28, 0.28)
        lidar_position[0] += layout_rng.uniform(-0.12, 0.12)
        # Include a chair in every activity class, in a consistent layout
        # position, to avoid a trivial chair-presence label shortcut.
        chair_x = layout_rng.uniform(-1.1, 1.1)
        chair_y = shift + layout_rng.uniform(1.55, 1.85)
        chair = [
            ((chair_x - 0.12, chair_y, 0.435), (0.52, 0.55, 0.08), (0.30, 0.26, 0.20)),
            ((chair_x - 0.38, chair_y, 0.72), (0.07, 0.55, 0.52), (0.30, 0.26, 0.20)),
        ]
        for x in (-0.32, 0.08):
            for y in (-0.21, 0.21):
                chair.append(((chair_x + x, chair_y + y, 0.20), (0.065, 0.065, 0.40), (0.28, 0.23, 0.18)))
        if case == "sitting":
            objects = chair
            actors[0]["position"][0:2] = [chair_x, chair_y]
        else:
            objects.extend(chair)
        if case == "standing":
            actors[0]["position"][0:2] = [motion_rng.uniform(-1.1, 1.1), shift + motion_rng.uniform(-0.2, 0.35)]
            actors[0]["yaw"] = motion_rng.choice([0.0, 0.35, 2.8, 3.141592653589793])
        for a in actors:
            if a["activity"] == "Walking":
                a["speed"] = round(a["speed"] * motion_rng.uniform(0.91, 1.06), 3)
                a["position"][0] += motion_rng.uniform(-0.12, 0.12)
                if case != "crossing" and motion_rng.random() < 0.5:
                    a["position"][0] *= -1
                    a["yaw"] = 3.141592653589793
                direction = 1 if a["yaw"] == 0 else -1
                a["target"] = [a["position"][0] + direction * max(4.4, a["speed"] * frames / 25 + 0.1), a["position"][1]]
        objects.append(((3.2, 2.1 + 0.22 * k, 0.45), (0.6 + 0.15 * k, 0.6, 0.9), (0.45, 0.48, 0.52)))
    return {
        "scene": name, "case": case, "split": split, "seed": seed, "frames": frames,
        "fps": 25, "width": 1280, "height": 720, "actors": actors, "objects": objects,
        "room": room,
        "camera_position": camera_position,
        "lidar_position": lidar_position,
        "lidar_beams": 360, "camera_fov": 1.1, "dropout": dropout,
        "motion_family": f"{split}_layout_{k}_replicate_{replicate:03d}",
    }


def vector(values):
    return " ".join(f"{v:.8g}" for v in values)


def world_text(config):
    out = [
        "#VRML_SIM R2025a utf8", "",
        f'EXTERNPROTO "{BASE}objects/backgrounds/protos/TexturedBackground.proto"',
        f'EXTERNPROTO "{BASE}objects/backgrounds/protos/TexturedBackgroundLight.proto"',
        f'EXTERNPROTO "{BASE}objects/floors/protos/RectangleArena.proto"',
        f'EXTERNPROTO "{BASE}humans/pedestrian/protos/Pedestrian.proto"',
        "", "WorldInfo { basicTimeStep 10 }",
        "Viewpoint { orientation 0.306893 -0.290233 -0.906411 4.64817 position 0 -12 9 }",
        "TexturedBackground { }", "TexturedBackgroundLight { }",
        f'RectangleArena {{ floorSize {vector(config["room"])} wallHeight 2.5 wallThickness 0.1 }}',
    ]
    for a in config["actors"]:
        out += [f'DEF {a["def"]} Pedestrian {{', f'  name "{a["id"]}"',
                f'  translation {vector(a["position"])}', f'  rotation 0 0 1 {a["yaw"]:.8g}',
                f'  shirtColor {vector([x / 255 for x in a["shirt_rgb"]])}']
        if a["activity"] == "Walking":
            x, y, _ = a["position"]
            tx, ty = a["target"]
            out += ['  controller "pedestrian"', '  controllerArgs [',
                    f'    "--trajectory={x:.6g} {y:.6g}, {tx:.6g} {ty:.6g}"',
                    f'    "--speed={a["speed"]:.6g}"', '  ]']
        elif a["activity"] == "Sitting":
            out += ['  controller "dataset_pose"', '  controllerArgs [ "sitting" ]']
        else:
            out += ['  controller "<none>"']
        out += ['}']

    for index, (position, size, color) in enumerate(config["objects"]):
        name_field = f' name "furniture_{index:02d}"' if config["split"] != "pilot" else ""
        out += [f'Solid {{ translation {vector(position)}{name_field}', '  children [ Shape {',
                f'    appearance PBRAppearance {{ baseColor {vector(color)} roughness 1 metalness 0 }}',
                f'    geometry Box {{ size {vector(size)} }}', '  } ]', '}']

    out += [
        'Robot { name "Dataset_Sensor_Station" supervisor TRUE controller "capture_dataset"',
        f'  controllerArgs [ "{config["scene"]}" ]', '  children [',
        '    DEF RGB_CAMERA Camera {', f'      translation {vector(config["camera_position"])}',
        '      rotation 0 0 1 1.5707963268', '      name "camera"',
        f'      width {config["width"]} height {config["height"]} fieldOfView {config["camera_fov"]}',
        '      recognition Recognition { segmentation TRUE occlusion 2 frameThickness 0 }', '    }',
        '    DEF LASER Lidar {', f'      translation {vector(config["lidar_position"])}',
        '      name "lidar"', f'      horizontalResolution {config["lidar_beams"]}',
        '      numberOfLayers 1 fieldOfView 6.283185 verticalFieldOfView 0.1',
        '      minRange 0.05 maxRange 12 type "fixed" projection "cylindrical" noise 0',
        '    }', '  ]', '}', '',
    ]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="pilot")
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--replace-planned", action="store_true",
                        help="Allow exact regeneration of a configured but never captured sequence.")
    args = parser.parse_args()
    if args.replicates < 1 or args.frames < 1:
        parser.error("replicates and frames must be positive")
    # Current room size and straight walking paths are designed for 4s clips.
    if args.frames > 100:
        parser.error("Pilot straight paths support at most 100 frames; use more independent clips instead.")
    (WEBOTS / "scenarios").mkdir(parents=True, exist_ok=True)
    (WEBOTS / "worlds").mkdir(parents=True, exist_ok=True)
    for index in range(1, args.replicates + 1):
        for case in args.case or CASES:
            config = make_case(case, args.split, index, args.frames)
            config_path = WEBOTS / "scenarios" / f'{config["scene"]}.json'
            world_path = WEBOTS / "worlds" / f'{config["scene"]}.wbt'
            contents = json.dumps(config, indent=2) + "\n"
            can_replace = args.replace_planned and not (ROOT / "data/simulation" / config["scene"]).exists()
            if config_path.exists() and config_path.read_text(encoding="utf-8") != contents and not can_replace:
                raise FileExistsError(f"Different configuration already exists: {config_path}")
            if world_path.exists() and world_path.read_text(encoding="utf-8") != world_text(config) and not can_replace:
                raise FileExistsError(f"Different world already exists: {world_path}")
            config_path.write_text(contents, encoding="utf-8")
            world_path.write_text(world_text(config), encoding="utf-8")
            print(config["scene"], world_path)


if __name__ == "__main__":
    main()
