"""Frozen multi-seed replay, using the exact single-seed condition generator and batch size."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data import checked
from gate_model import inputs
from model import features, load, retained
from protocol import conditions, Predictor
from train_gcn_tcn import classification_metrics


class SharedPredictor(Predictor):
    """Avoid recomputing the same frozen GCN and raw history for every seed."""
    def forward(self,x,m):
        held, signals = inputs(x,m)
        feat, age, idx = features(x,m,held)
        base = self.nets[0].encoder.base
        valid = held[...,3:4]
        z = base.gcn1(held*valid,base.A)*valid
        z = base.gcn2(z,base.A)*valid
        denominator = valid.sum(2).clamp_min(1.)
        plain = z.sum(2)/denominator
        logits = []
        for net in self.nets:
            if net.decay is None:
                pose = plain
            else:
                alpha = retained(net.decay(feat).squeeze(-1),age,idx)
                pose = (z*alpha.unsqueeze(-1)).sum(2)/denominator
            gains = net.encoder.gains(signals)
            fused = torch.cat((pose*gains[...,:1], m[...,:4]*gains[...,1:]),-1)
            logits.append(base.classifier(base.tcn(fused.transpose(1,2))[:,:,-1]))
        return torch.stack(logits)


def replay(cfg):
    common = cfg[0]
    manifest = checked(common["manifest"],common["windows"])
    meta = json.loads(manifest.read_text(encoding="utf8"))
    if (meta["test_used"] or meta["classes"]!=["Walking","Standing","Sitting"]
            or meta["fps"]!=25 or meta["window_frames"]!=32):
        raise ValueError("Wrong dataset")
    src = checked(manifest.with_name("validation.npz"),meta["splits"]["validation"]["sha256"])
    with np.load(src,allow_pickle=False) as f:
        x,m,y,domain,people = (f[k] for k in ("X","motion","y","domain","subject"))
    if len(set(people))!=9 or np.bincount(y).tolist()!=[1289,2062,1806]:
        raise ValueError("Wrong validation cohort")
    weights = checked(common["weights"],common["weight_sha"])
    nets = [load(weights,c,meta["classes"]) for c in cfg]
    predict = SharedPredictor(nets)
    groups = {"Combined":np.ones(len(y),bool),"SAFER":domain=="SAFER","UP-Fall":domain=="UP-Fall"}
    rows = []
    for z,b,case in conditions(x,m):
        pred = predict(z,b)
        # Every condition: compare one batch of every arm to its ordinary forward pass.
        a,u = torch.from_numpy(z[:32]).cuda(),torch.from_numpy(b[:32]).cuda()
        original = torch.stack([net(a,u) for net in nets])
        torch.testing.assert_close(original,predict.forward(a,u),atol=0,rtol=0)
        if not np.array_equal(pred[:,:32],original.argmax(2).cpu().numpy()):
            raise ValueError("Graph mismatch")
        for c,p in zip(cfg,pred):
            sha = hashlib.sha256(p.astype("<i8")).hexdigest()
            for name,mask in groups.items():
                r = classification_metrics(y[mask],p[mask])
                rows.append(dict(training_seed=c["training_seed"],model=c["group"],domain=name,
                     **case,prediction_sha256=sha,accuracy=r["accuracy"],macro_f1=r["macro_f1"],
                     **{k+"_f1":v["f1"] for k,v in r["per_class"].items()},confusion=r["confusion_matrix"]))
    primary = np.mean([r["macro_f1"] for r in rows if r["model"]=="J3" and r["domain"]=="Combined"
                       and r["kind"]=="outage" and r["frames"]])
    return dict(rows=rows,J3_outage=float(primary))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["full"],required=True)
    parser.add_argument("--split",choices=["validation"],required=True)
    parser.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
        result = replay(json.loads(Path("config.json").read_text(encoding="utf8")))
    print(json.dumps(result,allow_nan=False))
