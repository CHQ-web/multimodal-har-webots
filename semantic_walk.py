"""Paired W/St revisions with a frozen M10 Sitting decision and no abstention changes."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from semantic_three_way import balance, optimize, stack_inputs

ARMS = ("M9", "M10", "M11", "M12", "M13", "M14")
STRONG = np.log(3.0)


def sustained(box, stamp, frame, accepted):
    """Minimum of two aligned image-plane velocities, in box heights per second."""
    ids = np.flatnonzero(accepted)
    _, first = np.unique(frame[ids], return_index=True)
    ids = ids[first]
    if len(ids) < 6:
        return 0.
    t = (stamp[ids] - stamp[ids[0]]) / 1e9
    if np.any(np.diff(t) <= 0) or np.max(np.diff(t)) > .25:
        return 0.
    b = box[ids].astype(float)
    feet = np.column_stack([b[:, [0, 2]].mean(1), b[:, 3]])
    feet /= max(1., np.median(b[:, 3] - b[:, 1]))
    slopes = []
    for ix in np.array_split(np.arange(len(ids)), 2):
        if t[ix[-1]] - t[ix[0]] < .2:
            return 0.
        u = t[ix] - t[ix].mean()
        slopes.append(u @ feet[ix] / (u @ u))
    a, b = slopes
    return max(0., a @ b / max(np.linalg.norm(a), np.linalg.norm(b), 1e-9))


def switch(m10, margin):
    return np.where((m10 == 0) | (m10 == 1), (margin > 0).astype(int), m10)


def gate_design(base, cam, radar, quality, speed):
    # Conflict is directional. All features use current-window inputs only.
    walk = (base == 0).astype(float)
    stand = (base == 1).astype(float)
    opposite = np.maximum(0., -cam * radar / 9)
    return np.stack(np.broadcast_arrays(1., walk * (radar > 0), stand * (radar < 0),
                    opposite, (radar > 0) * np.tanh(speed), 1 - quality), axis=-1)


def fit_policy(y, tracks, train, m10, visual, laser, x, speed, present):
    # Only covered training W/St samples are eligible. Equal weight per class and track.
    use = train & (y < 2)
    target = y[use]
    w = balance(target, tracks[use])[None, :] * np.isin(m10[:, use], [0, 1])
    active = w * present[use]
    if not all(active[:, target == k].sum() > 0 for k in [0, 1]):
        raise ValueError("Both moving and static examples with LiDAR are required")
    active /= active.sum()
    def nll(g):
        z = visual[:, use] + laser[use] * g
        return (active * (np.logaddexp(0, z) - target * z)).sum()
    def loss(beta):
        return nll(expit(x[:, use] @ beta)) + .01 * (beta @ beta)
    beta = optimize(loss, np.zeros(x.shape[-1]))
    const = minimize_scalar(nll, bounds=(0, 1), method="bounded")
    if not const.success:
        raise ValueError(const.message)
    # Threshold halfway between training track-balanced class means.
    speed_means = [np.average(speed[use][target == k], weights=w[:, target == k].sum(0))
                   for k in [0, 1]]
    if not speed_means[0] > speed_means[1]:
        raise ValueError("No positive speed evidence")
    return dict(beta=beta.tolist(), fixed=float(const.x),
                mean=float((active * expit(x[:, use] @ beta)).sum()),
                speed_means=speed_means, threshold=float(np.mean(speed_means)),
                gate_train_windows=int((active.sum(0) > 0).sum()), strong=float(STRONG))


def variants(base, m9, m10, post, cam, radar, gate10, coef, quality, speed, present, y, tracks, train):
    pure = stack_inputs(base, post, cam, radar * 0) @ coef
    visual = pure[..., 1] - pure[..., 0]
    laser = radar * coef[3]
    old = visual + laser * gate10
    np.testing.assert_array_equal(switch(m10, old), m10)
    x = gate_design(base, cam, radar, quality, speed)
    model = fit_policy(y, tracks, train, m10, visual, laser, x, speed, present)
    gate = expit(x @ model["beta"])
    limit = model["threshold"]
    high = (base == 0) & (visual <= -STRONG)
    moving = speed >= limit
    # Hard protection vs two bounded soft shifts (each at most log odds of 3).
    protect = np.where(high, STRONG, 0.)
    motion = STRONG * np.clip(speed / limit - 1, 0., 1.)
    offset = protect + motion
    def apply(g, shift=offset):
        return switch(m10, visual + laser * g - shift)
    preds = dict(M9=m9, M10=m10, M11=switch(m10, np.where(high, -1., old)),
                 M12=switch(m10, np.where(moving, -1., old)),
                 M13=apply(gate, 0.), M14=apply(gate))
    for name, value in (("original", gate10), ("unit", 1.), ("mean", model["mean"]),
                        ("constant", model["fixed"]), ("zero", 0.)):
        preds["M13_" + name] = apply(value, 0.)
        preds["M14_" + name] = apply(value)
    preds["M14_no_speed"] = apply(gate, protect)
    preds["M14_no_protect"] = apply(gate, motion)
    traces = dict(visual=visual, laser=laser, gate=gate, gate10=gate10, offset=offset,
                  speed=speed, high=high, moving=moving, present=present)
    return preds, traces, model
