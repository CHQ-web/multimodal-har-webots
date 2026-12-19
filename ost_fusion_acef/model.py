"""E and F use the reference backbone and prediction code from A."""
from reference_loader import load as load_reference, predict


def load(weights, cfg, classes):
    if cfg["group"] not in ("E", "F"):
        raise ValueError("Expected an E/F snapshot")
    return load_reference(weights, dict(cfg, group="A"), classes)
