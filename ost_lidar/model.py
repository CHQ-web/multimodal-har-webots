"""Causal post-assignment gates. Inputs are the frozen, corrected L1 proposals."""
from math import exp

GROUPS = ("L1","L2","L3","L4","L5")


def gate(group, pose, distance, cost, margin, t, prev):
    if group not in GROUPS:
        raise ValueError(group)
    mask = pose["mask"]
    joints, legs = sum(mask), sum(mask[11:17])
    strong = joints >= 6 and legs >= 2
    dt = (t-prev[1])*1e-9 if prev is not None else None
    if dt is not None and dt <= 0:
        raise ValueError("Noncausal input")
    known = dt is not None and dt <= .25
    diff = abs(distance-prev[2]) if known else 0.
    limit = .22+2*dt if known else None
    if group != "L5":
        if group in ("L2","L4") and known and diff > limit:
            return "range", None
        if group in ("L3","L4") and not strong:
            return "pose", None
        return "accept", None

    # Fixed, interpretable weights. A stale history has zero weight.
    geometry = .6*max(0.,1-cost/.85)+.4*min(1.,margin/.35)
    skeleton = .5*min(1.,joints/12)+.5*min(1.,legs/4)
    weight = .55*exp(-dt/.25) if known else 0.
    temporal = exp(-.5*(diff/limit)**2) if known else 0.
    score = (1-weight)*(.60*geometry+.40*skeleton)+weight*temporal
    if known and diff > .55+3*dt:
        return "range", score
    return ("accept" if score>=.55 else "score"), score
