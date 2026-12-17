"""Read only the pinned validation features. Historical scores stay with the parent."""
import hashlib
import json
from pathlib import Path

import numpy as np


def checked(path, digest):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Changed input: " + path.name)
    return path


def validation(cfg):
    manifest = checked(cfg["manifest"], cfg["windows"])
    meta = json.loads(manifest.read_text(encoding="utf8"))
    if meta["test_used"] or meta["classes"] != ["Walking", "Standing", "Sitting"]:
        raise ValueError("Unexpected validation manifest")
    path = checked(manifest.with_name("validation.npz"), meta["splits"]["validation"]["sha256"])
    with np.load(path, allow_pickle=False) as z:
        x, motion, labels, people = (z[k] for k in ("X", "motion", "y", "subject"))
    if (x.shape != (1070, 32, 17, 4) or motion.shape != (1070, 32, 5)
            or np.bincount(labels).tolist() != [289, 427, 354] or len(set(people)) != 6):
        raise ValueError("Wrong SAFER cohort")
    return x, motion, labels, people, meta["classes"]


def masks(x):
    visible = x[..., 3] > 0.5
    ids = np.flatnonzero(visible)
    for seed in range(2026, 2031):
        order = np.random.default_rng(seed).permutation(ids)
        for pct in range(0 if seed == 2026 else 10, 51, 10):
            n = round(len(order) * pct / 100)
            z = x.copy(order="C")
            z.reshape(-1, 4)[order[:n]] = 0
            missing = 100 * (1 - (len(ids) - n) / visible.size)
            yield pct, seed, z, missing
