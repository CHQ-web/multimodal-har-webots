"""OST full validation worker. Labels and grouping stay in the evaluator's parent."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import torch
from data import checked, masks
from outages import grid, outage
from masked_gcn_tcn import ReferenceGCNTCN


def scenarios(x,m):
    for pct,seed,z,_ in masks(x):
        yield ("clean" if not pct else f"random_{pct}_{seed}"),z,m
    for part,pos,n in grid():
        if n:
            z,v,_=outage(x,m,part,pos,n)
            yield f"{part}_{pos}_{n}",z,v
    for factor in (90,110):
        v=m.copy()
        v[:,:,3]*=factor/100
        yield f"height_{factor}",x,v


class Predictor:
    """Fixed 32-window graph, padded last batch only in eval mode."""
    def __init__(self,cfg,model):
        state=torch.load(checked(model["weights"],model["sha"]),map_location="cpu",weights_only=True)
        if (state["model"]!="reference" or state["classes"]!=cfg["classes"]
                or state["windows_sha256"]!=cfg["windows"] or state["epoch"]!=model["epoch"]
                or state.get("arm","F0")!=model["arm"]):
            raise ValueError("Incompatible model")
        self.net=ReferenceGCNTCN().cuda().eval()
        self.net.load_state_dict(state["state_dict"])
        if "adapter" in model:
            from memory_model import Memory
            adapter=torch.load(checked(model["adapter"],model["adapter_sha"]),map_location="cpu",weights_only=True)
            if (adapter["parent"]!=model["gate_sha"] or adapter["arm"]!=model["variant"]
                    or adapter["epoch"]!=model["selected"] or adapter.get("base",model["sha"])!=model["sha"]):
                raise ValueError("Incompatible memory adapter")
            net=Memory(self.net,adapter["gate"],"J3")
            net.restore(adapter)
            self.net=net.cuda().eval()
        self.strip=model["arm"] in ("F1","F3")
        self.x=torch.zeros(32,32,17,4,device="cuda")
        self.m=torch.zeros(32,32,5,device="cuda")
        for _ in range(5):
            self.net(self.x,self.m)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
            self.out=self.net(self.x,self.m)

    def __call__(self,x,m):
        if self.strip:
            m=m.clone()
            m[...,2:4]=0
        result=torch.empty(len(x),3,device="cuda")
        for offset in range(0,len(x),32):
            i=slice(offset,offset+32)
            n=len(x[i])
            self.x[:n].copy_(x[i])
            self.m[:n].copy_(m[i])
            self.graph.replay()
            result[i].copy_(self.out[:n])
        if not torch.isfinite(result).all():
            raise ValueError("Invalid logits")
        return result.argmax(1).byte().cpu().numpy()


@torch.no_grad()
def evaluate(cfg):
    with np.load(checked(cfg["features"],cfg["sha"]),allow_pickle=False) as a:
        if set(a.files)!=set("x m val vm u b".split()):
            raise ValueError("Unexpected inputs")
        data={"validation":(a["val"],a["vm"]),"xrf":(a["x"],a["m"]),
              "xrf_tracked":(a["u"],a["b"])}
        tracked=a["u"],a["b"]
    nets={k:Predictor(cfg,v) for k,v in cfg["models"].items()}
    predictions={}
    for source,(x,m) in data.items():
        records={}
        def generate():
            yield from scenarios(x,m)
            if source=="xrf":
                yield "tracked",tracked[0],tracked[1]
        for name,z,v in generate():
            h=hashlib.sha256(np.ascontiguousarray(z))
            h.update(np.ascontiguousarray(v))
            tx,tm=torch.from_numpy(z).cuda(),torch.from_numpy(v).cuda()
            output={}
            for tag,net in nets.items():
                if tag.endswith("_10") and name not in ("clean","pose_tail_16","tracked"):
                    continue
                pred=net(tx,tm)
                output[tag]=base64.b64encode(zlib.compress(pred.tobytes())).decode("ascii")
            records[name]=dict(inputs=h.hexdigest(),predictions=output)
        predictions[source]=records
    return dict(predictions=predictions,features=cfg["sha"],xrf_windows=len(data["xrf"][0]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["full"],required=True)
    parser.add_argument("--split",choices=["validation"],required=True)
    parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=False
    with torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps(evaluate(json.loads(Path("config.json").read_text(encoding="utf8")))))
