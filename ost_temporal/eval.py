"""Matched temporal comparison, evaluated in the Open-ScientistTwo subprocess."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",choices=["full"],required=True)
    p.add_argument("--split",choices=["validation"],required=True)
    p.parse_args()
    import numpy as np
    import torch
    from data import checked, validation, masks
    from masked_gcn_tcn import ReferenceGCNTCN
    from safer_lstm import GraphLSTM
    from outages import grid, outage, hold
    from train_gcn_tcn import classification_metrics
    from model import predict
    cfg = json.loads(Path("config.json").read_text(encoding="utf8"))
    x, m, y, people, classes = validation(cfg)
    name = cfg["model"]
    net = {"reference":ReferenceGCNTCN, "gcn_lstm":GraphLSTM}[name]()
    state = torch.load(checked(cfg["weights"],cfg["weight_sha"]), map_location="cpu", weights_only=True)
    if (state["windows_sha256"] != cfg["windows"] or state["classes"] != classes
            or state["model"] != name or state["epoch"] != cfg["epoch"]):
        raise ValueError("Wrong checkpoint or data")
    net.load_state_dict(state["state_dict"],strict=True)
    net.to(cfg["device"]).eval()
    inputs, rows = hashlib.sha256(), []
    subjects = [people==pid for pid in sorted(set(people))]

    def score(z, b, condition, source="", position="", frames=0, pct=0, seed=0):
        inputs.update(z.tobytes())
        inputs.update(b.tobytes())
        pred = predict(net,z,b)
        s = classification_metrics(y,pred)
        rows.append(dict(model=name,condition=condition,source=source,position=position,
                         frames=frames,pct=pct,seed=seed,macro_f1=s["macro_f1"],accuracy=s["accuracy"],
                         subject_accuracy=float(np.mean([(y[t]==pred[t]).mean() for t in subjects])),
                         **{c+"_f1":s["per_class"][c]["f1"] for c in classes},cm=s["confusion_matrix"]))
        return pred

    clean = score(x,m,"clean")
    for pct,seed,z,_ in masks(x):
        if pct:
            score(z,m,"random",pct=pct,seed=seed)
    for source,pos,n in grid():
        if n:
            z,b,_ = outage(x,m,source,pos,n)
            score(z,b,"zero",source,pos,n)
            a,c = hold(z,b)
            score(a,c,"hold",source,pos,n)
    payload = dict(clean_macro_f1=rows[0]["macro_f1"], rows=rows, inputs=inputs.hexdigest(),
                   clean_predictions=clean.tolist(),parameters=sum(t.numel() for t in net.parameters()))
    raw = json.dumps(payload,allow_nan=False,sort_keys=True)
    lock = Path("expected.sha256")
    if lock.exists() and hashlib.sha256(raw.encode()).hexdigest() != lock.read_text().strip():
        raise ValueError("Second inference pass failed to reproduce all conditions")
    print(raw)


if __name__=="__main__":
    main()
