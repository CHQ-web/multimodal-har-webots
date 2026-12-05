"""Freeze Baseline A before the first held-out test run."""

import argparse
import json
from pathlib import Path
from datetime import datetime

from run_visual_baseline import ROOT, RESULTS, DATA, SCRIPTS, runtime_metadata, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, default=RESULTS / "training/run_20261202_000837_934192")
    args = parser.parse_args()
    run = args.training_run.resolve()
    checkpoint = run / "best_model.pth"
    metrics = json.loads((run / "training_metrics.json").read_text(encoding="utf-8"))
    config = json.loads((run / "training_config.json").read_text(encoding="utf-8"))
    if metrics["status"] != "completed_train_validation_only" or not metrics["test_untouched"]:
        raise RuntimeError("Expected a completed train/validation-only run")
    if sha256(checkpoint) != metrics["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint checksum mismatch")
    if sha256(ROOT / "baseline_model.py") != config["model_source_sha256"]:
        raise RuntimeError("Model implementation differs from the training run")
    dataset = Path(config["dataset_dir"])
    for split, expected in config["dataset_sha256"].items():
        if sha256(dataset / f"{split}_dataset.npz") != expected:
            raise RuntimeError(f"Training dataset changed: {split}")
    manifest_path = DATA / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test = [e for e in manifest["sequences"] if e["split"] == "test"]
    if len(test) != 6 or any(e["state"] != "structural_QA_pass" for e in test):
        raise RuntimeError("Expected six validated held-out scenes")
    if any((RESULTS / e["scene"] / "tracking").exists() for e in test):
        raise RuntimeError("Test inference already exists; do not create a retrospective freeze")
    protocol = {
        "group": "A_standard_visual_ByteTrack", "frozen_at": datetime.now().isoformat(),
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "best_epoch": metrics["best_epoch"], "validation_macro_f1": metrics["validation"]["macro_f1"],
        "dataset_sha256": config["dataset_sha256"], "manifest_sha256": sha256(manifest_path),
        "test_scenes": [e["scene"] for e in test],
        "source_sha256": {name: sha256(ROOT / name) for name in (
            "baseline_model.py", "webots_tracking.py", "webots_pose.py", "webots_pose_association.py",
            "build_webots_training_dataset.py", "train_gcn_tcn.py")},
        "runtime": runtime_metadata(),
        "tracking_iou": 0.5,
        "action_window_frames": 32, "action_inference_stride": 1,
        "minimum_valid_joints": 6, "minimum_valid_pose_frames": 24,
        "proposal_metric_scope": "visible simulator actor boxes; causal person-frame predictions; warm-up frames 1-31 excluded from action coverage",
        "attribution_rule": "first geometrically matched GT identity per track is its owner, evaluation only",
        "test_tuning_prohibited": True,
    }
    path = RESULTS / "baseline_A_frozen_protocol.json"
    if path.exists():
        raise FileExistsError(f"Existing freeze: {path}")
    path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Frozen Baseline A checkpoint {protocol['checkpoint_sha256']}; {len(test)} test scenes")
    print(path)


if __name__ == "__main__":
    main()
