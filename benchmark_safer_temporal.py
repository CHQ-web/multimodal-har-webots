"""Paired wall-clock latency for the two verified CUDA classifiers on resident data."""
import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from evaluate_ost_temporal import NAMES
from masked_gcn_tcn import ReferenceGCNTCN
from ost_safer.data import checked, validation
from real_data import table, write_json
from safer_lstm import GraphLSTM
from safer_quality import read, require


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    folder = p.parse_args().run.resolve()
    verified = read(folder/"verification.json")
    require(verified["status"]=="PASS" and not verified["test_used"],"Unverified experiment")
    claims = read(checked(folder/"claims.json",verified["files"]["claims.json"]))
    models = {}
    for name, cls in zip(NAMES,(ReferenceGCNTCN,GraphLSTM)):
        entry = next(c for c in claims if c["label"]==name)
        snap = folder/entry["snapshot"]
        cfg = read(checked(snap/"config.json",entry["files"]["config.json"]))
        for f in ("baseline_model.py","masked_gcn_tcn.py","safer_lstm.py"):
            checked(Path(__file__).parent/f,entry["files"][f])
        model = cls()
        ckpt = torch.load(checked(cfg["weights"],cfg["weight_sha"]),map_location="cpu",weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        models[name] = model.cuda().eval()
        x,m,*_ = validation(cfg)
    x,m = torch.from_numpy(x).cuda(),torch.from_numpy(m).cuda()
    results,raw = [],[]
    out = folder/("timing_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir()
    for batch in (1,32):
        for i in range(240):
            start = i*batch % (len(x)-batch+1)
            a,b = x[start:start+batch],m[start:start+batch]
            for name in (NAMES if i%2==0 else NAMES[::-1]):
                model = models[name]
                torch.cuda.synchronize()
                before = perf_counter_ns()
                scores = model(a,b)
                torch.cuda.synchronize()
                ms = (perf_counter_ns()-before)/1e6
                del scores
                if i>=40:
                    raw.append(dict(model=name,batch=batch,iteration=i-40,ms=ms))
        for name in NAMES:
            times = [r["ms"] for r in raw if r["batch"]==batch and r["model"]==name]
            results.append(dict(model=name,batch=batch,median_ms=float(np.median(times)),
                                p95_ms=float(np.percentile(times,95)),calls=len(times)))
    table(out/"timings.csv",raw,list(raw[0]))
    write_json(out/"latency.json",dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
               cuda=torch.version.cuda, warmup=40,scope="full classifier only, resident FP32, sync each call",
               results=results))
    print(out,results)


if __name__=="__main__":
    main()
