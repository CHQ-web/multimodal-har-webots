"""Open-ScientistTwo validation-only joint replay. Use I's exact batch size and inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data import checked, masks
from gate_model import load as load_i
from model import load
from outages import grid, outage
from train_gcn_tcn import classification_metrics


class Predictor:
    """Replay a whole batch of five frozen classifiers in one graph, without padding."""
    def __init__(self, nets):
        self.nets = nets
        self.x = torch.zeros(32,32,17,4,device="cuda")
        self.m = torch.zeros(32,32,5,device="cuda")
        for _ in range(4):
            self.forward(self.x,self.m)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.logits = self.forward(self.x,self.m)

    def forward(self,x,m):
        return torch.stack([net(x,m) for net in self.nets])

    def __call__(self,x,m):
        x,m = torch.from_numpy(x).cuda(),torch.from_numpy(m).cuda()
        output = torch.empty(len(self.nets),len(x),3,device="cuda")
        for start in range(0,len(x),32):
            a,b = x[start:start+32],m[start:start+32]
            if len(a)==32:
                self.x.copy_(a)
                self.m.copy_(b)
                self.graph.replay()
                output[:,start:start+32].copy_(self.logits)
            else:
                output[:,start:] = self.forward(a,b)
        if not torch.isfinite(output).all():
            raise ValueError("Nonfinite output")
        return output.argmax(-1).cpu().numpy()


def conditions(x,m):
    extended = [(s,"tail",n) for s in ("pose","box","both") for n in (20,24,28)]
    for kind, cases in (("outage",grid()),("extended",extended)):
        for source,position,frames in cases:
            z,b,_ = outage(x,m,source,position,frames)
            digest = hashlib.sha256(z)
            digest.update(b)
            yield z,b,dict(kind=kind,source=source,position=position,frames=frames,
                           extra_pct=None,seed=None,input_sha256=digest.hexdigest())
    for pct,seed,z,_ in masks(x):
        digest = hashlib.sha256(np.ascontiguousarray(z[...,3],dtype=np.uint8))
        yield z,m,dict(kind="random",source="random",position="",frames=None,extra_pct=pct,
                       seed=seed,input_sha256=digest.hexdigest())


def evaluate(cfg):
    parent = cfg["I"]
    manifest = checked(parent["manifest"],parent["windows"])
    meta = json.loads(manifest.read_text(encoding="utf8"))
    if (meta["test_used"] or meta["classes"]!=["Walking","Standing","Sitting"]
            or meta["fps"]!=25 or meta["window_frames"]!=32):
        raise ValueError("Unexpected manifest")
    src = checked(manifest.with_name("validation.npz"),meta["splits"]["validation"]["sha256"])
    with np.load(src,allow_pickle=False) as f:
        x,m,y,domain,people = (f[k] for k in ("X","motion","y","domain","subject"))
    if (x.shape!=(5157,32,17,4) or m.shape!=(5157,32,5) or len(set(people))!=9
            or np.bincount(y).tolist()!=[1289,2062,1806]):
        raise ValueError("Wrong cohort")
    path = checked(parent["weights"],parent["weight_sha"])
    nets = [(load_i if arm=="I" else load)(path,c,meta["classes"]) for arm,c in cfg.items()]
    predict = Predictor(nets)
    groups = {"Combined":np.ones(len(y),bool),"SAFER":domain=="SAFER","UP-Fall":domain=="UP-Fall"}
    rows = []
    for z,b,case in conditions(x,m):
        for arm,pred in zip(cfg,predict(z,b)):
            sha = hashlib.sha256(pred.astype("<i8")).hexdigest()
            for name,use in groups.items():
                r = classification_metrics(y[use],pred[use])
                rows.append(dict(model=arm,domain=name,**case,prediction_sha256=sha,
                                 accuracy=r["accuracy"],macro_f1=r["macro_f1"],
                                 **{k+"_f1":v["f1"] for k,v in r["per_class"].items()},
                                 confusion=r["confusion_matrix"]))
    means = {a:float(np.mean([r["macro_f1"] for r in rows if r["model"]==a and
             r["domain"]=="Combined" and r["kind"]=="outage" and r["frames"]])) for a in cfg}
    return dict(rows=rows,means=means,J3_outage=means["J3"],device=torch.cuda.get_device_name())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["full"],required=True)
    parser.add_argument("--split",choices=["validation"],required=True)
    parser.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        result = evaluate(json.loads(Path("config.json").read_text(encoding="utf8")))
    print(json.dumps(result,allow_nan=False))
