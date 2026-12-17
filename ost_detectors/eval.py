import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",required=True,choices=["full"])
    p.add_argument("--split",required=True,choices=["validation"])
    p.parse_args()
    import numpy as np
    from data import read_frames
    from model import sequence,metrics

    cfg = json.loads(Path("config.json").read_text(encoding="utf8"))
    output, parts = {}, []
    def scores(item):
        h,f,t,u = item
        return dict(low=metrics(h,f,.1), high=metrics(h,f,.5), tracked=metrics(t,u,0.))
    for name,c in cfg["sequences"].items():
        det = read_frames(c["csv"],c["csv_sha"],c["frames"],False)
        truth = read_frames(c["gt"],c["gt_sha"],c["frames"],True)
        if [len(x) for x in det]!=c["counts"]:
            raise ValueError("Incomplete detector replay")
        values = sequence(det,truth,c["fps"])
        if len(values[0])!=c["positives"]:
            raise ValueError("GT count mismatch")
        parts.append(values)
        output[name]=scores(values)
    pooled = [np.concatenate(x) for x in zip(*parts)]
    output["ALL"]=scores(pooled)
    sweep = [dict(conf=i/100,**metrics(*pooled[:2],i/100)) for i in range(10,96,5)]
    print(json.dumps(dict(person_f1=output["ALL"]["high"]["f1"],scores=output,sweep=sweep),
                     allow_nan=False,sort_keys=True))


if __name__=="__main__":
    main()
