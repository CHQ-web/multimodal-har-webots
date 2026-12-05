import csv
import json
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "data/simulation/webots_walk_001"

with (SCENE / "metadata.json").open(encoding="utf-8") as file:
    metadata = json.load(file)

fps = float(metadata["fps"])
width, height = int(metadata["width"]), int(metadata["height"])

with (SCENE / "ground_truth.csv").open(newline="", encoding="utf-8") as file:
    frame_ids = sorted({int(row["frame"]) for row in csv.DictReader(file)})

if frame_ids != list(range(1, len(frame_ids) + 1)) or not frame_ids:
    raise RuntimeError("Ground-truth frame numbers must be consecutive.")

images = [SCENE / "rgb" / f"{frame_id:04d}.png" for frame_id in frame_ids]
for path in images:
    if not path.is_file():
        raise FileNotFoundError(path)

output = SCENE / "video.mp4"
if output.exists():
    raise FileExistsError(f"Output already exists: {output}")

writer = cv2.VideoWriter(
    str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
)
if not writer.isOpened():
    raise RuntimeError("Cannot create video.")

try:
    for path in images:
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (height, width):
            raise RuntimeError(f"Invalid image or unexpected resolution: {path}")
        writer.write(image)
finally:
    writer.release()

print(f"Video generated: {output}")
print(f"Frames: {len(images)} | FPS: {fps:g} | Duration: {len(images) / fps:.2f}s")
