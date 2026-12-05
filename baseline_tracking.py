import cv2
import csv
import numpy as np

from pathlib import Path
from rfdetr import RFDETRNano
from rfdetr.assets.coco_classes import COCO_CLASSES
from trackers import ByteTrackTracker

ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "data" / "test.mp4"
OUT = ROOT / "results" / "tracking"
OUT.mkdir(parents=True, exist_ok=True)

model = RFDETRNano(device="cuda")

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("无法读取视频")

fps = cap.get(cv2.CAP_PROP_FPS)

tracker = ByteTrackTracker(
    high_conf_det_threshold=0.5,
    track_activation_threshold=0.6,
    lost_track_buffer=30,
    minimum_consecutive_frames=1,
    frame_rate=fps
)

# 输出视频使用720p
writer = cv2.VideoWriter(
    str(OUT / "tracked_video.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (1280, 720)
)

frame_id = 0

with open(OUT / "trajectories.csv", "w", newline="") as f:

    csv_writer = csv.writer(f)

    csv_writer.writerow([
        "frame", "track_id", "x1", "y1", "x2", "y2"
    ])

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_id += 1

        frame = cv2.resize(frame, (1280, 720))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        detections = model.predict(rgb, threshold=0.1)

        # 只保留人物
        mask = np.array([
            COCO_CLASSES[int(c)] == "person"
            for c in detections.class_id
        ], dtype=bool)

        detections = detections[mask]

        # ByteTrack跟踪
        tracked = tracker.update(detections)

        for box, track_id in zip(
            tracked.xyxy,
            tracked.tracker_id
        ):

            if track_id < 0:
                continue

            x1, y1, x2, y2 = map(int, box)

            cv2.rectangle(
                frame, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"Person ID: {track_id}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

            csv_writer.writerow([
                frame_id, track_id, x1, y1, x2, y2
            ])

        writer.write(frame)

        cv2.imshow("RF-DETR + ByteTrack", frame)

        print(f"Processing frame: {frame_id}")

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
writer.release()
cv2.destroyAllWindows()

print("Tracking completed!")