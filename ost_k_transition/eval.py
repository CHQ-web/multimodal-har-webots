"""Frozen causal inference on shared rolling windows. No event labels in this worker."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from data import checked
from masked_gcn_tcn import ReferenceGCNTCN
from model import Memory
from shared import CASES, POLICIES, rolling, forward


def load(c):
    def state(key,h):
        return torch.load(checked(c[key],c[h]),map_location="cpu",weights_only=True)
    base=ReferenceGCNTCN()
    w=state("weights","sha")
    a=state("adapter","adapter_sha")
    if (w.get("arm","F0")!=c["arm"] or w["epoch"]!=c["epoch"] or w["classes"]!=["Walking","Standing","Sitting"]
        or a["parent"]!=c["gate_sha"] or a["arm"]!=c["variant"] or a["epoch"]!=c["selected"]
        or a.get("base",c["sha"])!=c["sha"]):
        raise ValueError("Mismatched parent")
    base.load_state_dict(w["state_dict"])
    net=Memory(base,a["gate"],"J3")
    net.restore(a)
    return net.cuda().eval()


@torch.no_grad()
def evaluate(cfg):
    with np.load(checked(cfg["input"],cfg["sha"]),allow_pickle=False) as a:
        x,m=a["X"],a["motion"]
    cases=[]
    batches=[]
    for kind,n in CASES:
        arrays=rolling(x,m,kind,n)
        h=hashlib.sha256()
        for v in arrays:
            h.update(np.ascontiguousarray(v))
        cases.append(dict(source=kind,frames=n,input_sha=h.hexdigest(),labels=[],base=[]))
        batches.append(tuple(torch.from_numpy(v).cuda() for v in arrays))
    for c in cfg["models"]:
        net=load(c)
        def predict(z,b,f):
            if c["group"]=="K3":
                b=b.clone()
                b[...,2:4]=0
            return torch.cat([forward([net],z,b,f),net.encoder.base(z,b)[None]])
        buf=[torch.zeros_like(v[:32]) for v in batches[0]]
        for _ in range(4):
            predict(*buf)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
            logits=predict(*buf)
        for case,args in zip(cases,batches,strict=True):
            size=len(args[0])
            scores=torch.empty(4,size,3,device="cuda")
            for i in range(0,size,32):
                k=min(size-i,32)
                for dst,v in zip(buf,args):
                    dst[:k].copy_(v[i:i+k])
                g.replay()
                scores[:,i:i+k].copy_(logits[:,:k])
            if not torch.isfinite(scores).all():
                raise ValueError("Invalid output")
            z,b=args[0][:32],args[1][:32].clone()
            if c["group"]=="K3":
                b[...,2:4]=0
            torch.testing.assert_close(scores[0,:32],net(z,b),rtol=0,atol=0)
            if not case["frames"]:
                torch.testing.assert_close(scores[0],scores[1],rtol=0,atol=0)
            p=scores.argmax(-1).view(4,len(x),33).cpu().numpy()
            case["labels"].append(p[:3].tolist())
            case["base"].append(p[3].tolist())
        del g,logits,net
    return dict(conditions=cases,policies=POLICIES,events=len(x))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["full"],required=True)
    p.add_argument("--split",choices=["validation"],required=True)
    p.parse_args()
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps(evaluate(json.loads(Path("config.json").read_text(encoding="utf8")))))
