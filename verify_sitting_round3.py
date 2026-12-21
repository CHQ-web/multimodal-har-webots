"""Check the two exports and offline previews without running inference or loading test clips."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from real_data import BASE, checksum

OUT = BASE / "results/sitting_round3"


def records(filename):
    with (OUT / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf8"))
    for name, digest in summary["hashes"].items():
        assert checksum(OUT / name) == digest, name
    manifest = records("windows.csv")
    screening = records("screen.csv")
    assert len(screening) == len({row["take"] for row in screening}) == 266
    assert {row['take'] for row in screening if row['reason']=='selected'} == {row['take'] for row in manifest}
    assert Counter(r["reason"] for r in screening) == summary["dispositions"]
    hashes = json.loads((OUT / "frame_hashes.json").read_text(encoding="utf8"))
    n = len(manifest)
    assert len({r["sha"] for r in manifest}) == n == summary["windows"] == len(hashes)
    assert len({h for v in hashes.values() for h in v}) == 32 * n == summary["native_unique_frames"]
    assert Counter(r["subject"] for r in manifest) == summary["per_subject"]
    assert len(summary["per_subject"]) == summary["subjects"]
    html = (OUT / "review.html").read_text(encoding="utf8")
    cards = json.loads(html.split("const rows=",1)[1].split(";\n",1)[0])
    assert len(cards) == n
    native, aligned = [dict(np.load(OUT / name, allow_pickle=False))
                       for name in ("sitting_native15.npz","sitting_visual.npz")]
    for a in native,aligned:
        assert a["X"].shape == (n,32,17,4) and a["motion"].shape == (n,32,5)
        assert np.all(a["X"][:,:,11:,3] == 1) and np.all(a["X"][:,:,:,3].sum(2)>=14)
        assert np.all(a["y"]==2) and np.all(a["action"]=="Sitting") and not a["has_lidar"].any()
        assert np.isfinite(a["motion"]).all() and np.isfinite(a["X"]).all()
        assert list(a["window_id"]) == [r["window_id"] for r in manifest]
        assert list(a["group"]) == ["XRF55-S"+r["subject"] for r in manifest]
    assert np.all(np.diff(native["frame"],axis=1)==1)
    assert np.all(np.diff(aligned["grid_ms"],axis=1)==40)
    assert np.array_equal(native["grid_ms"][:,0],aligned["grid_ms"][:,0])
    age = aligned["grid_ms"] - aligned["source_ms"]
    assert age.min()>=0 and age.max()<68
    for i,(r,card) in enumerate(zip(manifest,cards,strict=True)):
        take = r["take"]
        assert card["take"]==take and re.fullmatch(r"\d{2}_37_(0[1-9]|1[0-4])",take)
        assert r["subject"]==take[:2] and r["role"]=="development_only"
        path = BASE / "datasets/XRF55_Sitting/scene1" / (take+".mkv")
        assert path == Path(r["source"]) and checksum(path)==r["sha"]
        assert len(hashes[take])==32
        indices = np.searchsorted(native["source_ms"][i],aligned["grid_ms"][i],"right")-1
        assert list(indices)==card["indices"] and len(set(indices))==int(r["aligned_unique"])
        for k in ["native_xy","confidence","frame","source_ms","X","boxes"]:
            assert np.array_equal(native[k][i,indices],aligned[k][i]), (take,k)
        assert np.allclose(np.array(card["kp"]),native["native_xy"][i]*.5,atol=.051)
        for f in native["frame"][i]:
            pic = cv2.imread(str(OUT/"preview"/take/f"{f}.jpg"))
            assert pic is not None and pic.shape==(360,640,3), (take,f)
    print("Validated", n, "windows,",summary["subjects"],"subjects,",32*n,"previews")
    print("Distinct source frames per model input",sorted(set(int(r["aligned_unique"]) for r in manifest)))
    print("Maximum source age (ms)",age.max())


if __name__ == "__main__":
    validate()
