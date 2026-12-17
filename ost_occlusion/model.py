"""Feature-level outages and causal inference for fixed SAFER checkpoints."""
import numpy as np
import torch

PARTS = (slice(0, 11), slice(11, 17))
POLICIES = ("zero", "hold", "equal", "adaptive")
SOURCES = ("pose", "upper", "lower", "box", "both")


def grid():
    yield "clean", "none", 0
    for source in SOURCES:
        for placement in ("middle", "tail"):
            for duration in (4, 8, 16):
                yield source, placement, duration


def outage(x, motion, source, placement, length):
    """No pixel edits. Re-entry cannot use the unobserved previous centre."""
    z, m = x.copy(), motion.copy()
    if source == "clean":
        return z, m, 0
    start = (32-length)//2 if placement == "middle" else 32-length
    stop = start + length
    if source != "box":
        part = {"upper": PARTS[0], "lower": PARTS[1]}.get(source, slice(None))
        z[:, start:stop, part, :] = 0
    if source in ("box", "both"):
        m[:, start:stop] = 0
        if stop < 32:
            m[:, stop, :2] = 0
    return z, m, start


def reliability(z, m):
    """Average per-frame votes for joint, skeleton-only, box-only inference."""
    upper, lower = [(z[:, :, part, 3] > .5).any(2) for part in PARTS]
    p = (11. * upper + 6. * lower) / 17.
    q = (m[..., 4] > .5).astype(float)
    votes = np.stack((p*q, p*(1-q), (1-p)*q), axis=-1).sum(1)
    total = votes.sum(1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("No valid evidence in window")
    return votes / total


def hold(z, m):
    """Carry observed body parts and box size only. No future interpolation."""
    x, b = z.copy(), m.copy()
    for t in range(1, z.shape[1]):
        for part in PARTS:
            missing = ~(z[:, t, part, 3] > .5).any(1)
            x[missing, t, part] = x[missing, t-1, part]
        missing = m[:, t, 4] < .5
        b[missing, t, 2:4] = b[missing, t-1, 2:4]
    return x, b


@torch.no_grad()
def probabilities(net, x, m):
    device = next(net.parameters()).device
    a, b = torch.from_numpy(x), torch.from_numpy(m)
    logits = torch.cat([net(u.to(device),v.to(device)) for u,v in zip(a.split(32),b.split(32))])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite output")
    return logits.softmax(1).cpu().numpy()


def classify(nets, policy, z, m):
    weights = reliability(z, m)
    if policy != "zero":
        z, m = hold(z, m)
    if policy in ("zero","hold"):
        weights[:] = (1,0,0)
    elif policy == "equal":
        weights[:] = 1/3
    elif policy != "adaptive":
        raise ValueError(policy)
    score = np.zeros((len(z), 3),dtype=float)
    for i,key in enumerate(("E1","E2","E3")):
        if weights[:,i].any():
            score += weights[:,i,None] * probabilities(nets[key], z, m)
    return score.argmax(1), weights.mean(0)
