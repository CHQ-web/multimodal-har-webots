"""Inference interface for the two snapshot classes. No labels enter predict()."""
import torch
from masked_gcn_tcn import ReferenceGCNTCN, MaskedGCNTCN


def load(weights, cfg, classes):
    name = "reference" if cfg["group"] in ("A", "C") else "masked"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if (state["windows_sha256"] != cfg["windows"] or state["model"] != name
            or state["classes"] != classes or state["epoch"] != cfg["epoch"]):
        raise ValueError("Checkpoint incompatible with snapshot")
    model = (ReferenceGCNTCN if name == "reference" else MaskedGCNTCN)()
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(cfg["device"]).eval()


@torch.no_grad()
def predict(model, skeleton, motion):
    device = next(model.parameters()).device
    x, m = torch.from_numpy(skeleton), torch.from_numpy(motion)
    logits = torch.cat([model(a.to(device), b.to(device))
                        for a, b in zip(x.split(32), m.split(32))])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite model output")
    return logits.argmax(1).cpu().numpy()
