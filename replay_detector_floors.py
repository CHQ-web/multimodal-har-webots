"""Exploratory input-floor sensitivity after validated detector replay."""
import argparse
import csv
from pathlib import Path

import numpy as np

from ost_detectors.data import read_frames
from ost_detectors.model import metrics, sequence
from real_data import checksum, table
from safer_quality import read, require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    out = p.parse_args().run
    receipt = read(out/"verification.json")
    require(receipt["status"] == "PASS" and receipt["verified_claims"] == 5, "Incomplete replay")
    for f in ("claims.json", "scores.csv"):
        require(checksum(out/f) == receipt["files"][f], "Changed results")
    with (out/"scores.csv").open(encoding="utf-8-sig") as stream:
        base = {r["detector"]+"_"+r["size"]: r for r in csv.DictReader(stream)
                if r["sequence"] == "ALL" and r["stage"] == "tracked"}
    rows = []
    for claim in read(out/"claims.json"):
        key = claim["label"]
        if key not in ("rf_nano_384", "yolo11n_640", "yolo26n_640"):
            continue
        folder = out/claim["snapshot"]
        require(checksum(folder/"config.json") == claim["files"]["config.json"], "Changed configuration")
        for f in ("data.py", "model.py"):
            require(checksum(Path(__file__).parent/"ost_detectors"/f) == claim["files"][f], "Changed scoring")
        clips = []
        for c in read(folder/"config.json")["sequences"].values():
            det = read_frames(c["csv"], c["csv_sha"], c["frames"], False)
            gt = read_frames(c["gt"], c["gt_sha"], c["frames"], True)
            clips.append((det, gt, c["fps"]))
        for floor in (.10, .20, .25):
            groups = [sequence([b[b[:,4] >= floor] for b in det], gt, fps)[2:]
                      for det, gt, fps in clips]
            result = metrics(*(np.concatenate(a) for a in zip(*groups)), 0.)
            if floor == .10:
                require(all(result[k] == int(base[key][k]) for k in ("tp", "fp", "fn")), "Baseline mismatch")
            rows.append(dict(model=key, floor=floor, **result))
            print(key, floor, result["tp"], result["fp"], result["f1"], flush=True)
    require(len(rows) == 9, "Incomplete sweep")
    table(out/"tracker_floors.csv", rows, list(rows[0]))


if __name__ == "__main__":
    main()
