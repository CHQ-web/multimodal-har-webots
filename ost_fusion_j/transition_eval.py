"""Causal, per-tick classification of real action boundaries. No labels enter inference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from ost_fusion_i.model import inputs
    from ost_fusion_j.model import features, retained
else:
    from gate_model import inputs
    from model import features, retained

POLICIES = ("hold","cut","off")
CASES = [("clean",0)]+[(kind,n) for kind in ("pose","both") for n in (4,8,16)]


def rolling(x,m,kind,n):
    """Remove actual observations once on the timeline, then slide 32 frames by one."""
    z,b = x.copy(),m.copy()
    intervention = np.zeros(b.shape[:2],dtype=np.float32)
    if n:
        lo,hi = 32-n//2,32+n//2
        intervention[:,lo:hi] = 1
        z[:,lo:hi] = 0
        if kind=="both":
            b[:,lo:hi] = 0
            b[:,hi,:2] = 0
    # Columns describe ticks -1 through +31 relative to the first target sample.
    ids = np.arange(33)[:,None]+np.arange(32)
    X = z[:,ids].reshape(-1,32,17,4)
    M = b[:,ids].reshape(-1,32,5)
    M[:,0,:2] = 0
    flags = intervention[:,ids].reshape(-1,32)
    return X,M,flags


def policies(x,held,age,idx,flags):
    # Reset only memory that crosses an injected gap. Actual past input to the TCN
    # stays untouched. "off" removes all imputed joints including natural ones.
    t = torch.arange(x.shape[1],device=x.device)[None,:]
    last_cut = torch.where(flags>.5,t,-1).cummax(1).values
    keep = (idx>last_cut.unsqueeze(-1)) & (age>=0)
    return (held,held*keep.unsqueeze(-1),x)


def forward(nets,x,m,flags):
    held,signals = inputs(x,m)
    feat,age,idx = features(x,m,held)
    base = nets[0].encoder.base
    versions = []
    for u in policies(x,held,age,idx,flags):
        valid = u[...,3:4]
        z = base.gcn1(u*valid,base.A)*valid
        z = base.gcn2(z,base.A)*valid
        versions.append((z,valid.sum(2).clamp_min(1.)))
    out = []
    for net in nets:
        gain = net.encoder.gains(signals)
        alpha = None if net.decay is None else retained(net.decay(feat).squeeze(-1),age,idx)
        for i,(z,denom) in enumerate(versions):
            # Current observations have unit retention. The identical gate signals
            # isolate the effect of adding/removing actual carried features.
            coded = z if alpha is None or i==2 else z*alpha.unsqueeze(-1)
            pose = coded.sum(2)/denom
            fused = torch.cat([pose*gain[...,:1],m[...,:4]*gain[...,1:]],-1)
            out.append(base.classifier(base.tcn(fused.transpose(1,2))[:,:,-1]))
    return torch.stack(out)


def evaluate(cfg):
    from data import checked
    from model import load
    configs = cfg["models"]
    common = configs[0]
    base = checked(common["weights"],common["weight_sha"])
    nets = [load(base,c,cfg["classes"]) for c in configs]
    with np.load(checked(cfg["input"],cfg["input_sha"]),allow_pickle=False) as f:
        x,m = f["X"],f["motion"]
    if x.shape!=(cfg["count"],64,17,4) or m.shape!=(cfg["count"],64,5):
        raise ValueError("Wrong time span")
    buffers = [torch.zeros(32,*shape,device="cuda") for shape in ((32,17,4),(32,5),(32,))]
    for _ in range(3):
        forward(nets,*buffers)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        logits = forward(nets,*buffers)
    predictions = []
    for kind,n in CASES:
        args = rolling(x,m,kind,n)
        digest = hashlib.sha256()
        for a in args:
            digest.update(np.ascontiguousarray(a))
        data = [torch.from_numpy(a).cuda() for a in args]
        size = len(data[0])
        scores = torch.empty((len(nets)*3,size,3),device="cuda")
        for i in range(0,size,32):
            batch = [t[i:i+32] for t in data]
            if len(batch[0])==32:
                for buf,t in zip(buffers,batch):
                    buf.copy_(t)
                graph.replay()
                scores[:,i:i+32].copy_(logits)
            else:
                scores[:,i:] = forward(nets,*batch)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite score")
        # Independently check ordinary logits on a batch spanning the boundary.
        x0,m0 = (a[:32] for a in data[:2])
        normal = torch.stack([net(x0,m0) for net in nets])
        torch.testing.assert_close(scores[::3,:32],normal,rtol=0,atol=0)
        if n==0:
            torch.testing.assert_close(scores[::3],scores[1::3],rtol=0,atol=0)
        pred = scores.argmax(-1).view(len(nets),3,len(x),33).byte().cpu().numpy()
        predictions.append(dict(source=kind,frames=n,input_sha=digest.hexdigest(),
                                labels=pred.tolist()))
    return dict(conditions=predictions,policies=POLICIES,
                emitted_predictions=int(len(CASES)*len(nets)*3*len(x)*33))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["full"],required=True)
    parser.add_argument("--split",choices=["validation"],required=True)
    parser.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad(),torch.cuda.stream(torch.cuda.Stream()):
        config = json.loads(Path("config.json").read_text(encoding="utf8"))
        result = evaluate(config)
    from data import checked
    from transition_metrics import trace_rows, paired, summarize
    events = json.loads(checked(config["events"],config["events_sha"]).read_text(encoding="utf8"))
    pairs = list(paired(trace_rows(result,events,config["models"])))
    result["effects"] = {arm:summarize([r for r in pairs if r["kind"]=="switch" and r["model"]==arm])
                         for arm in ("Iplus","J2","J3")}
    result["J2_delay_ms"] = result["effects"]["J2"]["delta_grid_ms"]
    print(json.dumps(result,allow_nan=False))
