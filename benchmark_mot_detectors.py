"""Paired batch-one timing, alternating model order on the same 30 frames."""
import argparse
from datetime import datetime
import logging
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from collect_mot_detectors import HERE, ARMS, load
from extract_mot import SEQUENCES, inspect_inputs, decode
from real_data import BASE, table, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=BASE)
    p.add_argument("--output",type=Path,default=HERE/"results/detector_timing")
    a = p.parse_args()
    output = a.output/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    print(output,flush=True)
    images = []
    for seq in SEQUENCES:
        archive,_,rows,_ = inspect_inputs(a.root,seq)
        with archive.open("rb") as stream:
            for i in np.linspace(0,len(rows)-1,10,dtype=int):
                images.append((seq,int(i),decode(stream,rows[i])))
    models = {}
    for name,side in ARMS:
        fn,_ = load(name,side)
        logging.getLogger("ultralytics").setLevel(logging.ERROR)
        for _,_,im in images[:12]:
            fn(im)
        models[f"{name}_{side}"] = fn
    records = []
    keys = list(models)
    for rnd in range(3):
        for j,(seq,i,im) in enumerate(images):
            k = (rnd+j)%len(keys)
            for key in keys[k:]+keys[:k]:
                torch.cuda.synchronize()
                t = perf_counter_ns()
                boxes = models[key](im)
                torch.cuda.synchronize()
                elapsed = (perf_counter_ns()-t)/1e6
                records.append(dict(model=key,sequence=seq,frame=i,repeat=rnd,ms=elapsed,count=len(boxes)))
        print("Completed repetition",rnd+1,flush=True)
    table(output/"timings.csv",records,list(records[0]))
    summary = {}
    for key in keys:
        ms = [r["ms"] for r in records if r["model"]==key]
        summary[key] = dict(calls=len(ms),median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)))
    write_json(output/"latency.json",dict(results=summary,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
               scope="decoded BGR to CPU person boxes, FP32, batch one, CUDA synchronized, 12 warmup calls per arm"))
    print(summary)


if __name__=="__main__":
    main()
