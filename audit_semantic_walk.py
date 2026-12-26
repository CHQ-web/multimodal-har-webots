"""Compare duplicate runs, matched hard labels, gate interventions and decision limits."""
import sys
from pathlib import Path
import numpy as np
from audit_three_way import t, verified
from semantic_three_report import measure
from semantic_walk import ARMS, switch


def check_pair(a, b):
    proof = verified(a)
    t.require(a.resolve() != b.resolve() and verified(b) == proof, "Duplicate run mismatch")
    for f, sha in proof["code"].items():
        t.checked(t.HERE / f, sha)
    return proof


def floor_margin(visual, laser, offset=0.):
    # Exact minimum of the Standing minus Walking margin over all gates in [0,1].
    return visual - offset + np.minimum(0., laser)


def evaluate(d, seeds, out):
    y = d["y"]
    preds = dict(zip(d["arms"].tolist(), d["pred"], strict=True))
    m10 = preds["M10"]
    groups = dict(Lobby=d["split"] == "validation", Floors=d["split"] == "floor_reviewed",
                  F4=d["scene"] == "F4", F8=d["scene"] == "F8")
    rows, summary, cases, matrices, limits = [], [], [], {}, []
    for name, idx in groups.items():
        for arm, p in preds.items():
            entries = []
            for j, seed in enumerate(seeds):
                a, b, labels = m10[j, idx], p[j, idx], y[idx]
                metrics, cm = measure(labels, b, a)
                del metrics["restored"], metrics["diverted"]
                metrics.update(changed=int(sum(a != b)),
                    rescued_walk=int(sum((labels == 0) & (a == 1) & (b == 0))),
                    lost_stand=int(sum((labels == 1) & (a == 1) & (b == 0))),
                    retained_sit=int(sum((labels == 2) & (a == 2) & (b == 2))),
                    lost_sit=int(sum((labels == 2) & (a == 2) & (b != 2))))
                entries.append(metrics)
                rows.append(dict(subset=name, arm=arm, seed=seed, **metrics))
                matrices[f"{name}_{arm}_{seed}"] = cm.tolist()
            summary.append(dict(subset=name, arm=arm, **{
                k: float(np.mean([e[k] for e in entries])) for k in entries[0]}))
        err = idx & (y == 0) & (m10 == 1)
        for arm, shift in (("M13", 0.), ("M14", d["offset"])):
            lo = floor_margin(d["visual"], d["laser"], shift)
            limits.append(dict(subset=name, arm=arm, errors=int(err.sum()),
                          unreachable=int((err & (lo > 0)).sum()), reachable=int((err & (lo <= 0)).sum()),
                          unique_windows=int(err.any(0).sum()),
                          tracks=len(set(zip(d["scene"][err.any(0)], d["track_id"][err.any(0)])))))
    for j, seed in enumerate(seeds):
        changed = np.any(d["pred"][:len(ARMS), j] != m10[j], axis=0)
        for i in np.flatnonzero(changed | ((y == 0) & (m10[j] == 1))):
            cases.append(dict(scene=d["scene"][i], window=d["window_id"][i], track=d["track_id"][i],
                         seed=seed, target=y[i], **{k: preds[k][j, i] for k in ARMS},
                         speed=d["speed"][i], visual=d["visual"][j, i], laser=d["laser"][i],
                         gate=d["gate"][j, i], offset=d["offset"][j, i]))
    t.write_rows(out / "cases.csv", cases)
    t.write_rows(out / "gate_bounds.csv", limits)
    t.write_rows(out / "summary.csv", summary)
    t.write_rows(out / "per_seed.csv", rows)
    t.write_json(out / "confusion.json", matrices)
    return groups, preds


def controls(d, groups, preds, model, out):
    y, m10 = d["y"], preds["M10"]
    rows = []
    # Retain the five seed values as a vector and permute only supported windows within scene.
    modes = dict(adaptive=d["gate"], original=d["gate10"], unit=1.,
                 mean=model["mean"], constant=model["fixed"], zero=0.)
    rng = np.random.default_rng(20261227)
    eligible = d["present"] & (m10[0] >= 0)
    blocks = [np.flatnonzero(eligible & (d["scene"] == s)) for s in np.unique(d["scene"])]
    for arm, shift in (("M13", 0.), ("M14", d["offset"])):
        def stats(g, name, idx):
            z = d["visual"] - shift + d["laser"] * g
            p = switch(m10, z)
            if name != "shuffle":
                expected = arm if name == "adaptive" else arm + "_" + name
                np.testing.assert_array_equal(p, preds[expected])
            sel = idx & eligible & (y < 2) & np.isin(m10, [0, 1])
            nll = np.logaddexp(0, z) - z * y
            return dict(changed_vs_adaptive=np.sum(p[:, idx] != preds[arm][:, idx]) / len(p),
                walk_stand=np.mean(p[:, idx & (y == 0)] == 1),
                stand_walk=np.mean(p[:, idx & (y == 1)] == 0),
                errors=np.sum((p[:, idx] != y[idx]) & (p[:, idx] >= 0)) / len(p),
                conditional_log_loss=nll[sel].mean(), n_scored=int(sel.sum()))
        for subset in ("Lobby", "Floors"):
            idx = groups[subset]
            for name, g in modes.items():
                rows.append(dict(subset=subset, arm=arm, mode=name, **stats(g, name, idx)))
            shuffles = []
            for _ in range(1000):
                v = d["gate"].copy()
                for ids in blocks:
                    v[:, ids] = d["gate"][:, rng.permutation(ids)]
                shuffles.append(stats(v, "shuffle", idx))
            rows.append(dict(subset=subset, arm=arm, mode="shuffle",
                             **{k: np.mean([r[k] for r in shuffles]) for k in shuffles[0]}))
    t.write_rows(out / "controls.csv", rows)


def worker(a, b, out):
    proof = check_pair(a, b)
    with np.load(a / "predictions.npz") as f:
        d = dict(f)
    groups, preds = evaluate(d, proof["seeds"], out)
    controls(d, groups, preds, t.read(a / "model.json"), out)
    t.write_json(out / "audit.json", dict(status="PASS", engine=t.REV, test_used=False,
        repeats=1000, permutation_seed=20261227, code=t.checksum(Path(__file__)),
        runs=[t.checksum(p / "verification.json") for p in (a, b)],
        files={p.name: t.checksum(p) for p in sorted(out.iterdir())}))


if __name__ == "__main__":
    a, b = map(Path, sys.argv[1:3])
    if len(sys.argv) == 4:
        worker(a, b, Path(sys.argv[3]))
    else:
        t.engine(t.OST.resolve())
        from open_scientisttwo.runner import execute
        out = a / ("audit_" + b.name)
        out.mkdir()
        execute([sys.executable, "-B", "-u", str(Path(__file__).resolve()), str(a), str(b),
                 str(out)], t.HERE, timeout=600)
        t.require((out / "audit.json").exists(), "Incomplete audit")
        print("PASS", out)
