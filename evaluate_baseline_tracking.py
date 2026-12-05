"""Evaluate frozen Baseline A using the official TrackEval metrics."""

import csv
import importlib.metadata
import json

import numpy as np
from trackeval.metrics import HOTA, Identity, CLEAR

from baseline_eval_common import EVALUATION, PROTOCOL, RESULTS, load_frozen_test, read_gt, read_tracks, iou_matrix, sha256


def trackeval_data(scene, frames, result_root=RESULTS):
    gt, tracks = read_gt(scene), read_tracks(scene, result_root)
    gt_ids = sorted({g["person_id"] for entries in gt.values() for g in entries})
    track_ids = sorted({t["track_id"] for entries in tracks.values() for t in entries})
    gmap, tmap = {v: i for i, v in enumerate(gt_ids)}, {v: i for i, v in enumerate(track_ids)}
    gt_id_frames, track_id_frames, scores = [], [], []
    for frame in range(1, frames + 1):
        g, t = gt.get(frame, []), tracks.get(frame, [])
        gt_id_frames.append(np.array([gmap[r["person_id"]] for r in g], dtype=int))
        track_id_frames.append(np.array([tmap[r["track_id"]] for r in t], dtype=int))
        scores.append(iou_matrix([r["box"] for r in g], [r["box"] for r in t]))
    return {"num_timesteps": frames, "num_gt_ids": len(gt_ids), "num_tracker_ids": len(track_ids),
            "num_gt_dets": sum(map(len, gt_id_frames)), "num_tracker_dets": sum(map(len, track_id_frames)),
            "gt_ids": gt_id_frames, "tracker_ids": track_id_frames, "similarity_scores": scores}


def extract(hota, identity, clear):
    return {"HOTA": float(np.mean(hota["HOTA"])), "DetA": float(np.mean(hota["DetA"])),
            "AssA": float(np.mean(hota["AssA"])), "LocA": float(np.mean(hota["LocA"])),
            "IDF1": float(identity["IDF1"]), "IDP": float(identity["IDP"]), "IDR": float(identity["IDR"]),
            "IDTP": int(identity["IDTP"]), "IDFP": int(identity["IDFP"]), "IDFN": int(identity["IDFN"]),
            "MOTA": float(clear["MOTA"]), "IDSW": int(clear["IDSW"]), "Frag": int(clear["Frag"]),
            "TP": int(clear["CLR_TP"]), "FP": int(clear["CLR_FP"]), "FN": int(clear["CLR_FN"])}


def main():
    protocol, entries = load_frozen_test()
    hota = HOTA()
    identity = Identity({"THRESHOLD": protocol["tracking_iou"], "PRINT_CONFIG": False})
    clear = CLEAR({"THRESHOLD": protocol["tracking_iou"], "PRINT_CONFIG": False})
    results = (dict(), dict(), dict())
    per_scene = []
    for entry in entries:
        scene = entry["scene"]
        data = trackeval_data(scene, entry["frames"])
        for metric, storage in zip((hota, identity, clear), results):
            storage[scene] = metric.eval_sequence(data)
        metrics = extract(*(r[scene] for r in results))
        per_scene.append({"scene": scene, "case": entry["case"], "gt_records": data["num_gt_dets"],
                          "tracker_records": data["num_tracker_dets"], **metrics})
        print(scene, f"HOTA={metrics['HOTA']:.4f}", f"IDF1={metrics['IDF1']:.4f}", f"IDSW={metrics['IDSW']}")
    combined = extract(*(metric.combine_sequences(r) for metric, r in zip((hota, identity, clear), results)))
    report = {"status": "frozen_test_tracking_evaluated", "trackeval_version": importlib.metadata.version("trackeval"),
              "protocol_sha256": sha256(PROTOCOL), "scope": "visible GT boxes; all tracker outputs; sequence-local IDs",
              "identity_and_CLEAR_iou": protocol["tracking_iou"], "HOTA_alpha": hota.array_labels.tolist(),
              "aggregate": combined, "per_scene": per_scene}
    EVALUATION.mkdir(parents=True, exist_ok=True)
    (EVALUATION / "tracking_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (EVALUATION / "tracking_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(per_scene[0]))
        writer.writeheader(); writer.writerows(per_scene)
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
