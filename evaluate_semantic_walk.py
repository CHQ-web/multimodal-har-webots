"""Open-ScientistTwo development replay and paired M11-M14 decisions."""
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from evaluate_semantic_three import (t, dataset, prepare, visual, evidence, build_bank, learn,
                                     REVIEW, PARENT, decide, fuse)
from semantic_walk import sustained, variants, ARMS

REFERENCE = t.RESULTS / "semantic_three_way/run_20261227_022233"
SHA = "506a550dfa5ecedda0b02e676dfd26832f638e751d266f3db282d9db9215e6be"


@torch.no_grad()
def worker(out):
    ref = t.read(t.checked(REFERENCE / "verification.json", SHA))
    parent = t.read(t.checked(PARENT / "verification.json", ref["parent"]))
    for receipt in (ref, parent):
        t.require(receipt["status"] == "PASS" and receipt["engine"] == t.REV and
                  not receipt["test_used"], "Reference provenance")
        for name, digest in receipt["code"].items():
            t.checked(t.HERE / name, digest)
    t.checked(REVIEW / "audit.json", parent["audit"])
    d = dataset()
    rivals, world, stamp, good, odom = prepare(d)
    seeds, base, accepted = visual(d, rivals)
    scores, counts, _ = evidence(d, accepted, world, stamp, good, base[0] >= 0)
    with np.load(t.checked(PARENT / "predictions.npz", parent["files"]["predictions.npz"])) as f:
        t.require(odom == parent["odom"] and seeds == ref["seeds"] == parent["seeds"] and
                  np.array_equal(accepted, f["accepted"]) and np.array_equal(fuse(base, scores), f["pred"])
                  and np.array_equal(d["window_id"], f["window_id"]), "Replay mismatch")
    bank, q = build_bank(d, accepted, world, stamp, good)
    prior, post, cam, radar, gate, coef = learn(d, base, bank, q, counts, scores)
    t.require(prior == t.read(t.checked(REFERENCE / "model.json", ref["files"]["model.json"])), "M10 drift")
    _, m9, m10 = decide(base, post, cam, gate * radar, coef)
    keep = d["split"] != "train"
    result = {k: d[k][keep] for k in ("scene", "track_id", "window_id", "split", "y")}
    with np.load(t.checked(REFERENCE / "predictions.npz", ref["files"]["predictions.npz"])) as f:
        for k, value in result.items():
            np.testing.assert_array_equal(f[k], value)
        for arm, pred in (("M9", m9), ("M10", m10)):
            np.testing.assert_array_equal(f["pred"][ref["arms"].index(arm)], pred[:, keep])
    speed = np.array([sustained(*args) for args in zip(d["boxes"], d["rgb_ns"], d["frame"], accepted, strict=True)])
    train = ~keep & (base[0] >= 0)
    present = counts["L8"][0] > 0
    preds, traces, model = variants(base, m9, m10, post, cam, radar, gate, coef, counts["L8w"][0],
                                   speed, present, d["y"], d["track_id"], train)
    for name, a in preds.items():
        np.testing.assert_array_equal(a < 0, m10 < 0)
        if name != "M9":
            np.testing.assert_array_equal(a == 2, m10 == 2)
    np.testing.assert_array_equal(preds["M13_original"], m10)
    for arm in ("M13", "M14"):
        for suffix in ("original", "unit", "constant", "mean", "zero"):
            np.testing.assert_array_equal(preds[arm][:, ~present], preds[arm+"_"+suffix][:, ~present])
    t.require(all(np.isfinite(a).all() for a in traces.values()), "Invalid evidence")
    result.update({k: v[..., keep] for k, v in traces.items()})
    np.savez_compressed(out / "predictions.npz", **result, arms=list(preds),
                        pred=np.stack(list(preds.values()))[:, :, keep])
    t.write_json(out / "model.json", model)
    t.write_json(out / "verification.json", dict(status="PASS", test_used=False, engine=t.REV,
        seeds=seeds, arms=ARMS, parent=SHA, paired_baseline_predictions=int(2 * len(seeds) * keep.sum()),
        code={f: t.checksum(t.HERE / f) for f in ("evaluate_semantic_walk.py", "semantic_walk.py")},
        files={p.name: t.checksum(p) for p in sorted(out.iterdir())}))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        torch.set_num_threads(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            worker(Path(sys.argv[1]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out = t.RESULTS / "semantic_walk" / datetime.now().strftime("run_%Y%m%d_%H%M%S")
        out.mkdir(parents=True)
        print(out, flush=True)
        execute([sys.executable, "-B", "-u", str(Path(__file__).resolve()), str(out)], t.HERE, timeout=1800)
        t.require((out / "verification.json").exists(), "Missing receipt")
        print("PASS", out)
