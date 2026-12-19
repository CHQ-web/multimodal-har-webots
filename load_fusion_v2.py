"""Load only verified development splits. Run directly for a CPU model input check."""
import argparse
from pathlib import Path

import numpy as np

from real_data import CLASSES, checksum
from safer_quality import read, require, check_features

DOMAINS = ("SAFER", "UP-Fall")


def load_fusion(folder):
    folder = Path(folder)
    receipt = read(folder / "verification.json")
    manifest = folder / "windows.json"
    require(receipt["status"] == "PASS" and receipt["verified_claims"] == 1
            and receipt["test_used"] is False and not any(receipt["overlap"].values())
            and receipt["manifest"] == checksum(manifest), "Missing or stale audit")
    report = folder / receipt["audit"] / "audit.json"
    require(checksum(report) == receipt["audit_sha256"]
            and read(report)["leakage_checks_failed"] == 0, "Invalid replay")
    meta = read(manifest)
    require(meta["classes"] == list(CLASSES) and meta["test_used"] is False
            and meta["fps"] == 25 and meta["window_frames"] == 32, "Unexpected data format")
    arrays = {}
    for split in ("train", "validation"):
        src = folder / (split + ".npz")
        require(checksum(src) == meta["splits"][split]["sha256"], "Changed " + split)
        with np.load(src, allow_pickle=False) as f:
            d = dict(f)
        check_features(d["X"], d["motion"])
        arrays[split] = d
    return arrays


def domain_class_weights(arrays):
    """Optional per-example loss weights, mean one, equal total per training cell."""
    train = arrays["train"]
    y, source = train["y"], train["domain"]
    weights = np.zeros(len(y), dtype=np.float64)
    for domain in DOMAINS:
        for label in range(len(CLASSES)):
            group = (source == domain) & (y == label)
            require(group.any(), "Missing domain/class group")
            weights[group] = len(y) / (len(DOMAINS) * len(CLASSES) * group.sum())
    require((weights > 0).all(), "Unexpected training category")
    return weights.astype(np.float32)


def smoke_test(folder):
    import torch
    from masked_gcn_tcn import MaskedGCNTCN, ReferenceGCNTCN
    from train_safer_gcn_tcn import criterion_for, loaders

    torch.set_num_threads(1)
    torch.manual_seed(2026)
    arrays = load_fusion(folder)
    criterion, weights = criterion_for(arrays["train"]["y"], "cpu")
    print("Class weights", weights.tolist())
    alternative = domain_class_weights(arrays)
    print("Optional source/class weight range", alternative.min(), alternative.max())
    for name, batcher in loaders(arrays, 32, 2026).items():
        print(name, "batches", len(batcher), "first batch", [tuple(t.shape) for t in next(iter(batcher))])
    with torch.inference_mode():
        for model in (ReferenceGCNTCN().eval(), MaskedGCNTCN().eval()):
            for split, d in arrays.items():
                ids = [np.flatnonzero((d["domain"] == source) & (d["y"] == label))[0]
                       for source in DOMAINS for label in range(3)]
                x, motion, y = (torch.from_numpy(d[k][ids]) for k in ("X", "motion", "y"))
                out = model(x, motion)
                require(out.shape == (6, 3) and torch.isfinite(out).all()
                        and torch.isfinite(criterion(out, y)), "Model input check failed")
                print(type(model).__name__, split, tuple(out.shape), "PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    smoke_test(parser.parse_args().folder)
