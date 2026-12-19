import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def signature(arrays):
    h=hashlib.sha256()
    for name,a in sorted(arrays.items()):
        h.update(str((name,a.shape,a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",required=True,choices=["full"])
    p.add_argument("--split",required=True,choices=["train","validation"])
    split=p.parse_args().split
    from data import inputs
    from model import evaluate_clip
    total=Counter()
    digests={}
    for r,data in inputs(Path.cwd(),split):
        stats,arrays=evaluate_clip(data,r["camera"],int(r["expected_frames"]),8 if split=="train" else 16)
        if stats["any_pose"]!=r["expected_good"]:
            raise ValueError("Baseline frame coverage mismatch")
        total.update(stats)
        digests[r["clip"]]=signature(arrays)
    print(json.dumps(dict(target_pose_coverage=total["target_good"]/total["frames"],
                          totals=total,signatures=digests),allow_nan=False))


if __name__=="__main__":
    main()
