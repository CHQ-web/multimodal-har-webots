"""Open-ScientistTwo validation entry. Receives only X and motion, in fixed order."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import checked
from gate_model import load as load_i
from model import load as load_j3
from reference_loader import load as load_reference


def evaluate(cfg):
    with np.load(checked(cfg["features"], cfg["feature_sha"]), allow_pickle=False) as data:
        if set(data.files) != {"X", "motion"}:
            raise ValueError("Unexpected input fields")
        x, m = [torch.from_numpy(data[key]).to(cfg["device"]) for key in ("X", "motion")]
    if x.shape != (112,32,17,4) or m.shape != (112,32,5):
        raise ValueError("Unexpected input layout")
    outputs = {}
    for name, c in cfg["models"].items():
        path = checked(c["weights"], c["weight_sha"])
        loader = {"A":load_reference,"F":load_reference,"I":load_i,"J3":load_j3}[c["group"]]
        # F was trained with joint and block dropout on the reference architecture.
        load_cfg = dict(c, group="A") if c["group"]=="F" else c
        model = loader(path, load_cfg, cfg["classes"]).requires_grad_(False).eval()
        with torch.inference_mode():
            logits = torch.cat([model(a,b) for a,b in zip(x.split(32), m.split(32), strict=True)])
        if logits.shape != (112,3) or not torch.isfinite(logits).all():
            raise ValueError("Invalid classifier output")
        outputs[name] = dict(pred=logits.argmax(1).tolist(), logits=logits.cpu().tolist())
    # Every window in this cohort has reference class Sitting. No score selects a model.
    return dict(j3_sitting_recall=outputs["J3_2026"]["pred"].count(2)/len(x),
                gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                input_sha=cfg["feature_sha"], outputs=outputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["full"])
    p.add_argument("--split", required=True, choices=["validation"])
    p.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(json.dumps(evaluate(json.loads(Path("config.json").read_text(encoding="utf8"))), allow_nan=False))
