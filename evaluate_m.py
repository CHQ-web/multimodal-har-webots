"""Cache frozen K3 scores and verify every baseline decision before M ablations."""
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from train_k import t, Memory, ReferenceGCNTCN
from evaluate_k_transition import K
from ost_fusion_j.transition_eval import rolling, CASES
from ost_occlusion.model import grid, outage
from ost_safer.data import masks
from report_f_debias import decode

T=t.RESULTS/"k_transition/run_20261222_003243"
DATA=t.RESULTS.parent/"processed/safer_upfall_v2/20261218_120925_053245"


def inputs():
    proof=t.read(T/"verification.json")
    cfg=t.read(t.checked(T/"snapshot/config.json",proof["snapshot"]["config.json"]))
    with np.load(t.checked(cfg["input"],cfg["sha"])) as a:
        x,m=a["X"],a["motion"]
    data=t.load_fusion(DATA)
    return cfg,data,x,m


def cases(data,x,m):
    for kind,n in CASES:
        yield f"event_{kind}_{n}",*rolling(x,m,kind,n)[:2]
    v=data["validation"]
    for kind,pos,n in grid():
        yield (f"{kind}_{pos}_{n}" if n else "clean"),*outage(v["X"],v["motion"],kind,pos,n)[:2]
    for pct,seed,z,_ in masks(v["X"]):
        if pct:
            yield f"random_{pct}_{seed}",z,v["motion"]


def predictor(c):
    def state(key,h):
        return torch.load(t.checked(c[key],c[h]),map_location="cpu",weights_only=True)
    base=ReferenceGCNTCN()
    base.load_state_dict(state("weights","sha")["state_dict"])
    a=state("adapter","adapter_sha")
    net=Memory(base,a["gate"],"J3")
    net.restore(a)
    net.cuda().eval()
    x=torch.zeros(32,32,17,4,device="cuda")
    m=torch.zeros(32,32,5,device="cuda")
    for _ in range(5):
        net(x,m)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        logits=net(x,m)

    def predict(z,b):
        _keep_alive=net
        y=torch.empty(len(z),3,device="cuda")
        for i in range(0,len(z),32):
            k=min(32,len(z)-i)
            x[:k].copy_(z[i:i+k])
            m[:k].copy_(b[i:i+k])
            graph.replay()
            y[i:i+k].copy_(logits[:k])
        return y.cpu().numpy()
    return predict


@torch.no_grad()
def cache(out):
    cfg,data,x,m=inputs()
    proof=t.read(T/"verification.json")
    old=t.read(t.checked(T/"predictions.json",proof["files"]["predictions.json"]))["conditions"]
    sources=t.read(K/"verification.json")["sources"]
    models=[(i,c) for i,c in enumerate(cfg["models"]) if c["group"]=="K3"]
    nets=[predictor(c) for _,c in models]
    seeds=[c["training_seed"] for _,c in models]
    refs=[t.read(Path(sources[str(s)]["folder"])/"inference.json")["predictions"]["validation"] for s in seeds]
    scores={}
    for j,(key,z,b) in enumerate(cases(data,x,m)):
        u=torch.from_numpy(z).cuda()
        v=torch.from_numpy(b).cuda()
        v[...,2:4]=0
        y=np.stack([net(u,v) for net in nets])
        if j<len(CASES):
            ref=np.stack([np.asarray(old[j]["labels"][i][0]).flatten() for i,_ in models])
        else:
            ref=np.stack([decode(r[key]["predictions"]["K3"],len(z)) for r in refs])
        t.require(np.isfinite(y).all() and np.array_equal(y.argmax(-1),ref),key+" mismatch")
        scores[key]=y
        (out/"progress.txt").write_text(key)
    np.savez(out/"scores.npz",**scores)
    t.write_json(out/"cache.json",dict(seeds=seeds,sha=t.checksum(out/"scores.npz"),
                 verified=sum(a.shape[0]*a.shape[1] for a in scores.values()),engine=t.REV,
                 script=t.checksum(Path(__file__)),test_used=False))


if __name__=="__main__":
    if sys.argv[1:2]==["--worker"]:
        torch.set_num_threads(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            cache(Path(sys.argv[2]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out=t.RESULTS/"m_transition"/datetime.now().strftime("run_%Y%m%d_%H%M%S")
        out.mkdir(parents=True)
        print(out,flush=True)
        execute([sys.executable,"-B","-u",str(Path(__file__).resolve()),"--worker",str(out)],t.HERE,timeout=3600)
        t.require((out/"cache.json").exists(),"Cache missing")
        print("PASS",out)
