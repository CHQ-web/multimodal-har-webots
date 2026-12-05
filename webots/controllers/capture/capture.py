from controller import Supervisor

from pathlib import Path
import csv
import json
import math

robot = Supervisor()

TIMESTEP = 40  # milliseconds
TOTAL_FRAMES = 100

camera = robot.getDevice("camera")
lidar = robot.getDevice("lidar")

camera.enable(TIMESTEP)
lidar.enable(TIMESTEP)
lidar.enablePointCloud()

person = robot.getFromDef("PERSON1")
camera_node = robot.getFromDef("RGB_CAMERA")
lidar_node = robot.getFromDef("LASER")

ROOT = Path(__file__).resolve().parents[3]

OUTPUT = ROOT / "data/simulation/webots_walk_001"

RGB_DIR = OUTPUT / "rgb"
RGB_DIR.mkdir(parents=True, exist_ok=True)

# 保存仿真参数和传感器标定信息
metadata = {
    "fps": 1000 / TIMESTEP,
    "width": camera.getWidth(),
    "height": camera.getHeight(),
    "camera_fov": camera.getFov(),
    "camera_position": camera_node.getPosition(),
    "camera_rotation_matrix": camera_node.getOrientation(),
    "lidar_position": lidar_node.getPosition(),
    "lidar_rotation_matrix": lidar_node.getOrientation(),
    "lidar_resolution": 360,
    "activity": "Walking"
}

with open(
    OUTPUT / "metadata.json",
    "w"
) as f:
    json.dump(metadata, f, indent=4)


with open(
    OUTPUT / "lidar.csv", "w", newline=""
) as lf, open(
    OUTPUT / "ground_truth.csv", "w", newline=""
) as gf:

    lidar_writer = csv.writer(lf)
    gt_writer = csv.writer(gf)

    lidar_writer.writerow([
        "frame", "timestamp", "beam",
        "distance", "x", "y", "z", "valid"
    ])

    gt_writer.writerow([
        "frame", "timestamp", "person_id",
        "activity", "x", "y", "z"
    ])

    for frame in range(1, TOTAL_FRAMES + 1):

        if robot.step(TIMESTEP) == -1:
            break

        timestamp = robot.getTime()

        # 1. 获取RGB图像
        camera.getImage()

        status = camera.saveImage(
            str(RGB_DIR / f"{frame:04d}.png"),
            100
        )

        if status != 0:
            raise RuntimeError("Image save failed")

        # 2. 获取LiDAR距离和点云
        ranges = lidar.getRangeImage()
        points = lidar.getPointCloud()

        for beam, (distance, point) in enumerate(
            zip(ranges, points)
        ):

            valid = (
                math.isfinite(distance)
                and math.isfinite(point.x)
                and math.isfinite(point.y)
                and math.isfinite(point.z)
            )

            lidar_writer.writerow([
                frame,
                timestamp,
                beam,
                distance if valid else "",
                point.x if valid else "",
                point.y if valid else "",
                point.z if valid else "",
                int(valid)
            ])

        # 3. 获取人物真实位置
        x, y, z = person.getPosition()

        gt_writer.writerow([
            frame,
            timestamp,
            "P001",
            "Walking",
            x, y, z
        ])

        print(
            f"Frame {frame}: "
            f"{len(ranges)} LiDAR points"
        )

print("Simulation data capture completed.")