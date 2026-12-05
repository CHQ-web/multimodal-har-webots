from pathlib import Path
import argparse
import csv

import cv2
import numpy as np
from rfdetr import RFDETRNano
from rfdetr.assets.coco_classes import COCO_CLASSES
from trackers import ByteTrackTracker


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Track people in a Webots video.")
    parser.add_argument("--scene", default="webots_walk_001")
    parser.add_argument("--show", action="store_true", help="Display the live preview.")
    args = parser.parse_args()

    video = ROOT / "data" / "simulation" / args.scene / "video.mp4"
    out = ROOT / "results" / args.scene / "tracking"
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(
        str(out / "tracked_video.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (1280, 720),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create tracking video.")

    frame_id = 0
    tracked_frames = 0
    track_ids = set()

    try:
        model = RFDETRNano(device="cuda")
        tracker = ByteTrackTracker(
            high_conf_det_threshold=0.5,
            track_activation_threshold=0.6,
            lost_track_buffer=30,
            minimum_consecutive_frames=1,
            frame_rate=fps,
        )

        with (out / "trajectories.csv").open("w", newline="") as track_file, (
            out / "detections.csv"
        ).open("w", newline="") as detection_file:
            track_csv = csv.writer(track_file)
            detection_csv = csv.writer(detection_file)
            track_csv.writerow(["frame", "track_id", "x1", "y1", "x2", "y2"])
            detection_csv.writerow(["frame", "confidence", "x1", "y1", "x2", "y2"])

            while True:
                success, frame = cap.read()
                if not success:
                    break

                frame_id += 1
                frame = cv2.resize(frame, (1280, 720))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                detections = model.predict(rgb, threshold=0.1)
                person_mask = np.array([
                    COCO_CLASSES[int(c)] == "person" for c in detections.class_id
                ], dtype=bool)
                detections = detections[person_mask]

                for box, confidence in zip(detections.xyxy, detections.confidence):
                    detection_csv.writerow([frame_id, float(confidence), *box.tolist()])

                tracked = tracker.update(detections)
                count = 0
                for box, track_id in zip(tracked.xyxy, tracked.tracker_id):
                    if track_id < 0:
                        continue

                    track_id = int(track_id)
                    x1, y1, x2, y2 = map(int, box)
                    track_ids.add(track_id)
                    count += 1

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame, f"Person ID: {track_id}", (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                    )
                    track_csv.writerow([frame_id, track_id, x1, y1, x2, y2])

                tracked_frames += int(count > 0)
                writer.write(frame)
                print(f"Frame {frame_id}: detections={len(detections)}, tracks={count}")

                if args.show:
                    cv2.imshow("Webots RF-DETR + ByteTrack", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(f"Tracking completed: {frame_id} frames, {tracked_frames} with tracks")
    print(f"Distinct Track IDs: {sorted(track_ids)}")
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
