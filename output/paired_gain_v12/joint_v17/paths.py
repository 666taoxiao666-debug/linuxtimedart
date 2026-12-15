"""Conditional residual paths and a four-node constrained convex action."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

HOUR = 3_600_000_000_000
K = 48
BAND = .02
TOLL = .04
LEFT, RIGHT = np.triu_indices(4, 1)
EDGE = np.eye(4)[RIGHT] - np.eye(4)[LEFT]
GRID = np.array([0., 1, -1, 2, -2, 4, -4, 8, -8, 16, -16]) / 400
LAWS = ("joint", "product", "rank", "recent")
MODELS = (*LAWS, "marginal")
PARAMS = [(k, w) for k in (20, 80, 320) for w in (.5, 2.)]


def features(anchor, forecast, prob, state):
    """Powers already expressed as fractions of rated power."""
    movement = np.diff(forecast, axis=1, prepend=anchor[:, None])
    regimes = np.column_stack([state == 1, state == 2])
    groups = (anchor[:, None] / .2, forecast / .2, movement / .1,
              (prob[..., 2] - prob[..., 0]) / .5, prob[..., 1] / .35, regimes)
    x = np.column_stack([group / np.sqrt(group.shape[1]) for group in groups])
    if not np.isfinite(x).all():
        raise ValueError("invalid issue features")
    return x


def neighbors(issue, units, x):
    nearest = np.full((len(issue), K), -1, dtype=np.int32)
    recent = np.full_like(nearest, -1)
    for unit in np.unique(units):
        rows = np.flatnonzero(units == unit)
        rows = rows[np.argsort(issue[rows])]
        times = issue[rows]
        if np.any(np.diff(times) <= 0):
            raise ValueError("duplicate unit at origin")
        ready = np.searchsorted(times + 5 * HOUR, times, side="right")
        active = np.flatnonzero(ready >= K)
        recent[rows[active]] = rows[ready[active, None] + np.arange(-K, 0)]
        for start in range(0, len(active), 256):
            idx = active[start:start + 256]
            past = rows[:ready[idx[-1]]]
            age = (times[idx, None] - issue[past]) / HOUR - 5
            distance = cdist(x[rows[idx]], x[past], "sqeuclidean") + age / 672
            distance[age < 0] = np.inf
            nearest[rows[idx]] = past[distance.argsort(kind="stable")[:, :K]]
    return nearest, recent


def reorder(paths, template):
    rank = template.argsort(axis=1, kind="stable").argsort(axis=1)
    return np.take_along_axis(np.sort(paths, axis=1), rank, axis=1)


def moments(values):
    return np.stack([np.clip(values / BAND, -1, 1).mean(axis=1),
                     (np.abs(values) < BAND).mean(axis=1) / BAND], axis=-1)


def summarize(paths, product=False):
    """Each row contains 4 local and 6 edge pairs (gradient, curvature)."""
    n = len(paths)
    stats = np.empty((n, 10, 2))
    stats[:, :4] = moments(paths)
    root = np.empty((n, 6))
    for i, (left, right) in enumerate(zip(LEFT, RIGHT)):
        for start in range(0, n, 256):
            sl = slice(start, start + 256)
            a, b = paths[sl, :, left], paths[sl, :, right]
            if product:
                delta = (b[:, :, None] - a[:, None, :]).reshape(len(a), -1)
            else:
                delta = b - a
            stats[sl, 4 + i] = moments(delta)
            root[sl, i] = np.sqrt(abs(delta)).mean(axis=1)
    return stats, root


def crps(paths, target):
    ordered = np.sort(paths, axis=1)
    weights = (2 * np.arange(K) - K + 1) / K
    dispersion = (ordered * weights[None, :, None]).mean(axis=1)
    return (abs(ordered - target[:, None, :]).mean(axis=1) - dispersion).mean(axis=1)


def graph(stats, penalty, coupling):
    design = np.vstack([np.eye(4), EDGE])
    weights = np.r_[np.ones(4), np.full(6, coupling / 3)]
    linear = (stats[..., 0] * weights) @ design
    quadratic = np.einsum("bi,ij,ik->bjk", stats[..., 1] * weights, design, design,
                          optimize=True)
    quadratic += penalty * np.eye(4)
    return linear, quadratic


def soft(value):
    return np.sign(value) * np.maximum(abs(value) - TOLL, 0.)


def continuous(linear, quadratic, center):
    """Return increments relative to V15. Box applies to the total action."""
    action = np.zeros_like(center)
    lo, hi = -.04 - center, .04 - center
    done = np.zeros(len(action), dtype=bool)
    for _ in range(100):
        previous = action.copy()
        for j in range(4):
            diagonal = quadratic[:, j, j]
            other = np.sum(quadratic[:, j] * action, axis=1) - diagonal * action[:, j]
            action[:, j] = np.clip(soft(linear[:, j] - other) / diagonal, lo[:, j], hi[:, j])
        # Each row stops on its own iteration even when later rows change.
        action[done] = previous[done]
        done |= np.max(abs(action - previous), axis=1) < 1e-12
        if done.all():
            break
    gradient = (quadratic @ action[..., None])[..., 0] - linear
    projected = np.clip(soft(action - gradient), lo, hi)
    if np.max(abs(projected - action), initial=0.) > 1e-8:
        raise ArithmeticError("projected optimality residual")
    return action


def discrete(linear, quadratic, center, action):
    nearest = abs((center + action)[..., None] - GRID).round(12).argmin(axis=-1)
    projected = GRID[nearest] - center
    a = projected.copy()
    for _ in range(100):
        changed = False
        for j in range(4):
            choices = GRID[None, :] - center[:, j, None]
            diag = quadratic[:, j, j]
            other = (quadratic[:, j] * a).sum(axis=1) - diag * a[:, j]
            cost = .5 * diag[:, None] * choices**2 + (other - linear[:, j])[:, None] * choices
            cost += TOLL * abs(choices)
            best = cost.argmin(axis=1)
            row = np.arange(len(a))
            improve = cost[row, best] < cost[row, nearest[:, j]] - 1e-14
            if improve.any():
                changed = True
                nearest[improve, j] = best[improve]
                a[improve, j] = choices[improve, best[improve]]
        if not changed:
            return projected, a
    raise ArithmeticError("discrete descent did not converge")


def evaluate(issue, units, x, residual, center, choices=None):
    """First compute all V1 actions, or only locked V2 actions. Scores are separate."""
    idx, last = neighbors(issue, units, x)
    mask = idx[:, 0] >= 0
    analog, recent = residual[idx[mask]], residual[last[mask]]
    ranked = reorder(analog, recent)
    np.testing.assert_array_equal(np.sort(ranked, axis=1), np.sort(analog, axis=1))
    out = {"idx": idx, "last": last}
    distribution = {}
    for law, samples in (("joint", analog), ("rank", ranked), ("recent", recent), ("product", analog)):
        stats, root = summarize(samples, law == "product")
        distribution[law] = stats
        out["root_" + law] = root
    distribution["marginal"] = distribution["joint"]
    for name in MODELS:
        options = range(len(PARAMS)) if choices is None else sorted({choices["joint"], choices[name]})
        for i in options:
            k, w = PARAMS[i]
            linear, quadratic = graph(distribution[name], k, 0. if name == "marginal" else w)
            step = continuous(linear, quadratic, center[mask])
            if choices is None:
                out[f"{name}_{i}"] = step
                continue
            if i == choices["joint"]:
                out[name] = step
                if name == "joint":
                    out["projected"], out["discrete"] = discrete(linear, quadratic, center[mask], step)
            if name != "joint" and i == choices[name]:
                out[name + "_tuned"] = step
    if choices is not None:
        out["crps_joint"] = crps(analog, residual[mask])
        out["crps_recent"] = crps(recent, residual[mask])
    return out
