"""Causal controls sharing the V15 information set. All returns are corrections in kW."""
from __future__ import annotations

import numpy as np
from scripts import paired_gain_v12 as original

POOL = ("ridge", "ridge_offset", "median", "median_offset", "tree", "tree_offset")
HALF = 28 * 24
PENALTY = 16.
HOUR = 3_600_000_000_000


def linear_controls(x, error, offset, actual, rows, hours):
    """Discounted least squares and preconditioned pinball updates at each maturity."""
    dims = x.shape[-1]
    output = np.empty((*error.shape, 14))
    targets = np.stack([error, error - offset], axis=-1)
    gram = np.zeros((dims, dims))
    rhs = np.zeros((dims, 14))
    penalty = PENALTY * np.eye(dims)
    last = hours[0]
    cursor = 0
    for current, idx in zip(hours, rows):
        while hours[cursor] + 5 <= current:
            ready = hours[cursor] + 5
            decay = np.exp2((last - ready) / HALF)
            gram *= decay
            rhs *= decay
            old = rows[cursor]
            design = x[old].reshape(-1, dims)
            residuals = targets[old].reshape(-1, 2)
            location = design @ np.linalg.solve(gram + penalty, rhs[:, 2:4])
            pseudo = location + .10 * np.sign(residuals - location)
            labels = np.column_stack([residuals, pseudo, actual[old].reshape(-1, 10)])
            gram += design.T @ design / len(design)
            rhs += design.T @ labels / len(design)
            last = ready
            cursor += 1
        decay = np.exp2((last - current) / HALF)
        beta = np.linalg.solve(gram * decay + penalty, rhs * decay)
        output[idx] = x[idx] @ beta
    return output


def tree_controls(x, error, offset, rows, hours):
    """Refit on the full, strictly mature prefix every 48 elapsed hours."""
    import lightgbm as lgb
    params = dict(objective="quantile", alpha=.5, num_leaves=7, min_data_in_leaf=50,
                  learning_rate=.06, num_threads=1, deterministic=True, seed=2024,
                  force_col_wise=True, verbosity=-1)
    pred = np.zeros((*error.shape, 2))
    order = np.concatenate(rows)
    counts = np.array([len(idx) for idx in rows])
    edges = np.r_[0, counts.cumsum()]
    begin = int(np.searchsorted(hours, hours[0] + 5))
    fits = 0
    while begin < len(hours):
        current = hours[begin]
        stop = np.searchsorted(hours, current + 48)
        mature = np.searchsorted(hours, current - 5, side="right")
        old = order[:edges[mature]]
        future = order[edges[begin]:edges[stop]]
        weights = np.exp2((hours[:mature] + 5 - current) / HALF) / (4 * counts[:mature])
        weights = np.repeat(weights, 4 * counts[:mature])
        weights /= weights.mean()
        train = x[old].reshape(-1, x.shape[-1])
        test_x = x[future].reshape(-1, x.shape[-1])
        for j, target in enumerate((error[old], error[old] - offset[old])):
            data = lgb.Dataset(train, label=target.ravel(), weight=weights)
            model = lgb.train(params, data, num_boost_round=40)
            pred[future, :, j] = model.predict(test_x, num_threads=1).reshape(-1, 4)
            fits += 1
        begin = stop
    return pred, fits


def refine(score, choice, rated):
    """Peak of the parabola through the selected signed point and both neighbors."""
    sizes = np.r_[0., original.ACTIONS[::2] * rated]
    utility = np.stack([score[..., ::2], score[..., 1::2]], axis=-1)
    side = np.where((choice < 0)[..., None], utility[..., 1], utility[..., 0])
    side = np.concatenate([np.zeros_like(choice[..., None]), side], axis=-1)
    peak = np.searchsorted(sizes, abs(choice))
    j = peak.clip(1, 4)
    left, center, right = np.moveaxis(np.take_along_axis(
        side, np.stack([j - 1, j, j + 1], axis=-1), axis=-1), -1, 0)
    dl, dr = sizes[j] - sizes[j - 1], sizes[j + 1] - sizes[j]
    slope_l, slope_r = (center - left) / dl, (right - center) / dr
    curvature = (slope_r - slope_l) / (dl + dr)
    interior = (peak > 0) & (peak < 5) & (curvature < -1e-12)
    shift = np.divide(-(slope_l + curvature * dl), 2 * curvature,
                      out=np.zeros_like(center), where=interior)
    return choice + np.sign(choice) * np.clip(shift, -dl / 2, dr / 2)


def project(delta, rated):
    grid = np.r_[0., original.ACTIONS * rated]
    return grid[abs(delta[..., None] - grid).round(10).argmin(axis=-1)]


def evaluate(issue, x, error, rates, sign, rated):
    steps = original.ACTIONS * rated
    sizes = abs(steps)
    rows = original.blocks(issue)
    times = np.unique(issue)
    hours = (times - times[0]) / HOUR
    actual = (abs(error[..., None]) - abs(error[..., None] - steps)) / sizes
    offset = original.choose(rates * sizes, steps)[0] / rated
    # Columns 7,8,9,10 of x contain the first and last pairs of rates.
    design = np.concatenate([x, rates[..., 2:8], offset[..., None] / .04], axis=-1)
    linear = linear_controls(design, error / rated, offset, actual, rows, hours)
    trees, fits = tree_controls(design, error / rated, offset, rows, hours)
    predictions = {}
    continuous = np.concatenate([linear[..., :4], trees], axis=-1)
    for i, name in enumerate(POOL):
        movement = continuous[..., i]
        if name.endswith("_offset"):
            movement = movement + offset
        predictions[name] = movement.clip(-.04, .04) * rated
    predictions["direct_gain"] = original.choose(linear[..., 4:].clip(-1, 1) * sizes, steps)[0]

    # Compute the shared-output fits before the per-head clipping.
    gap = actual - rates
    signed = (gap * np.sign(steps)).mean(axis=-1, keepdims=True)
    sides = gap.reshape(*error.shape, 5, 2).mean(axis=-2)
    targets = np.concatenate([gap, signed, sides], axis=-1)
    corrections = original.online(issue, x, targets, [x.shape[-1]])[0]
    reduced = np.delete(x, [23, 24], axis=-1)
    removed = original.online(issue, reduced, gap, [reduced.shape[-1]])[0]
    models = {"shared": corrections[..., 10:11] * np.sign(steps),
              "two_sides": np.tile(corrections[..., 11:13], (1, 1, 5)),
              "no_path": removed, "v15": corrections[..., :10]}
    for key, correction in models.items():
        score = (rates + correction).clip(-1, 1) * sizes
        predictions[key] = original.choose(score, steps)[0]
    score = (rates + models["v15"]).clip(-1, 1) * sizes
    choice, forced = original.choose(score, steps)
    predictions["v15_force"] = forced
    predictions["refined"] = refine(score, choice, rated)
    same = np.where(sign[..., None] * steps > 0, score, -np.inf)
    predictions["one_side"] = original.choose(same, steps)[0]
    return predictions, score.max(axis=-1), fits
