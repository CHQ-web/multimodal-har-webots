"""Model adapter copied into each Open-ScientistTwo modality snapshot."""
import torch
from prediction import predict
from masked_gcn_tcn import ReferenceGCNTCN
from safer_modalities import MotionOnly, SkeletonOnly


def load(weights, cfg, classes):
    kind, model_class = {
        "E1": ("reference", ReferenceGCNTCN),
        "E2": ("skeleton_only", SkeletonOnly),
        "E3": ("motion_only", MotionOnly),
        "C_no_box": ("reference", SkeletonOnly),
        "C_no_pose": ("reference", MotionOnly),
    }[cfg["group"]]
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if (state["windows_sha256"] != cfg["windows"] or state["model"] != kind
            or state["classes"] != classes or state["epoch"] != cfg["epoch"]):
        raise ValueError("Wrong modality checkpoint")
    model = model_class()
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(cfg["device"]).eval()
