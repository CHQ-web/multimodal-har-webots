"""Check completed split integrity and summarize the Webots dataset."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/simulation"
SPLITS = ("train", "validation", "test")
CASES = {"walking", "standing", "sitting", "crossing", "occlusion", "missing_lidar"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = json.loads((DATA / "dataset_manifest.json").read_text(encoding="utf-8"))
    sequences = manifest["sequences"]
    summary = {}
    families, seeds, videos = {}, {}, {}
    for split in ("pilot", *SPLITS):
        subset = [entry for entry in sequences if entry["split"] == split]
        if not subset or {entry["case"] for entry in subset} != CASES:
            raise RuntimeError(f"Missing scenario types in {split}.")
        if any(entry["state"] != "structural_QA_pass" for entry in subset):
            raise RuntimeError(f"Split {split} still contains unvalidated sequences.")

        classes = Counter()
        cases = Counter()
        total = Counter()
        for entry in subset:
            folder = ROOT / entry["data"]
            capture = entry["summary"]
            qa = entry["qa"]
            for filename, expected in capture["sha256"].items():
                if sha256(folder / filename) != expected:
                    raise RuntimeError(f"Checksum mismatch: {folder / filename}")

            cases[entry["case"]] += 1
            for field in ("frames", "actor_frames", "lidar_rows", "valid_lidar_returns",
                          "body_joint_rows", "unsupported_face_joint_rows"):
                total[field] += qa[field]
            total["fully_missing_lidar_scans"] += len(qa["missing_scan_frames"])
            total["bytes"] += sum(file.stat().st_size for file in folder.rglob("*") if file.is_file())
            with (folder / "ground_truth.csv").open(newline="", encoding="utf-8") as file:
                classes.update(row["activity"] for row in csv.DictReader(file))

            if split != "pilot":
                for item, lookup, label in (
                    (entry["motion_family"], families, "motion family"),
                    (entry["seed"], seeds, "seed"),
                    (capture["sha256"]["video.mp4"], videos, "video hash"),
                ):
                    previous = lookup.setdefault(item, split)
                    if previous != split:
                        raise RuntimeError(f"Cross-split duplicate {label}: {item}")

        summary[split] = {
            "sequences": len(subset), "case_counts": dict(cases),
            "actor_frame_labels": dict(classes), **dict(total),
        }

    formal_total = {name: sum(summary[s][name] for s in SPLITS) for name in (
        "sequences", "frames", "actor_frames", "lidar_rows", "valid_lidar_returns",
        "body_joint_rows", "unsupported_face_joint_rows", "fully_missing_lidar_scans", "bytes",
    )}
    report = {
        "status": "initial_dataset_structurally_validated",
        "held_out_split_integrity": "No duplicate motion family, seed, or encoded video hash across train/validation/test",
        "pilot_excluded_from_formal_splits": True,
        "splits": summary, "formal_total": formal_total,
        "limitations": [
            "Small controlled synthetic dataset; all actors share the Webots Pedestrian body mesh.",
            "Standing and sitting sequences are sustained static poses; add varied actions and explicitly labelled transitions before response-delay evaluation.",
            "Body joint axes are geometric proxies, not complete COCO landmark annotation; the five facial joints are unsupported.",
            "Walking is overrepresented; use training-only class weighting or collect more independent standing and sitting motion sequences.",
            "Structural validation is not detector, tracker or classifier performance evaluation.",
        ],
    }
    (DATA / "dataset_overview.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
