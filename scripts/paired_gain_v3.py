"""Shrink conditional absolute-loss curves by correction exposure per forecast origin."""
from __future__ import annotations

import numpy as np
from scripts import paired_gain_v2 as v2

# paired_gain_v2.design: clock, GFS, station network, delayed farm, local, trajectories.
COLUMNS = np.arange(41)
WEATHER = [*range(1, 18), 19]
STATE = [18, *range(20, 28), 29]
ABLATIONS = dict(level=[28], paths=[28, *range(30, 41)], no_hour=COLUMNS[1:],
                 no_weather=np.delete(COLUMNS, WEATHER), no_state=np.delete(COLUMNS, STATE))
BASELINES = ("LUG", "direct", "solo", "tree")
CONTROLS = ("pooled_context", "state", "weather", "horizon", "marginal", "raw", "naive")
GRID = np.arange(17) / 8.
PREFERENCE = np.argsort(abs(GRID - 1), kind="stable")
PRIOR = .1 * (GRID - 1) ** 2


def category(values, lower, upper):
    return np.where(np.isfinite(values), np.digitize(values, [lower, upper]), 3)


def contexts(batch, rated):
    base = batch["LUG"]
    gust = batch["speed"] - batch["now"][..., None]
    features = dict(hour=np.arange(4), gfs=category(gust, -1, 1),
                    wind=category(batch["stations"][:, 1, None, None], -1.5, 1.5),
                    load=category(batch["local"][:, 0, None, None] / rated, .1, .9),
                    motion=category(batch["local"][:, 2, None, None] / rated, -.05, .05))
    return {k: np.broadcast_to(v, base.shape) for k, v in features.items()}


def cell(ctx):
    weather = 4 * ctx["wind"] + ctx["gfs"]
    state = 4 * ctx["load"] + ctx["motion"]
    return (ctx["hour"] * 16 + weather) * 16 + state


def empirical(index, size, origin, residual, correction):
    """One loss curve per context. Aggregate exposure by origin before measuring support."""
    exposure = np.abs(correction)
    total = np.bincount(index, exposure, minlength=size)
    pairs, inverse = np.unique(origin * size + index, return_inverse=True)
    by_issue = np.bincount(inverse, exposure)
    squares = np.bincount(pairs % size, by_issue ** 2, minlength=size)
    effective = np.divide(total ** 2, squares, out=np.zeros(size), where=squares > 0)
    counts = np.bincount(index, minlength=size)
    counts[total == 0] = 0
    loss = np.abs(residual - correction)
    curve = np.zeros((size, len(GRID)))
    for j, w in enumerate(GRID):
        change = np.abs(residual - w * correction) - loss
        np.divide(np.bincount(index, change, minlength=size), total,
                  out=curve[:, j], where=total > 0)
    return curve, effective, counts


def blend(stats, parent, naive=False):
    curve, effective, counts = stats
    n = counts if naive else effective
    ratio = n[:, None] / (128. + n[:, None])
    return ratio * curve + (1 - ratio) * parent


def choose(curves):
    return GRID[PREFERENCE[np.argmin(curves[:, PREFERENCE], axis=1)]]


def fit(batch, ctx, truth):
    base = batch["LUG"].astype(float)
    residual = (truth[:, None, :] - base).ravel()
    correction = (batch["direct"] - base).ravel()
    if not np.isfinite(residual).all() or not np.isfinite(correction).all():
        raise ValueError("Invalid calibration data")
    origins = np.unique(batch["issue"], return_inverse=True)[1]
    origin = np.repeat(origins, base.shape[1] * base.shape[2])
    index = cell(ctx).ravel()

    def stats(keys, size):
        return empirical(keys, size, origin, residual, correction)

    global_stats = stats(np.zeros_like(index), 1)
    all_cells = np.arange(4 * 16 * 16)
    weights = {}
    for pooled in (False, True):
        n_hours = 1 if pooled else 4
        size = n_hours * 256
        keys = index % size
        h = keys // 256
        hourly = stats(h, n_hours)
        weather = stats(keys // 16, n_hours * 16)
        state = stats(h * 16 + keys % 16, n_hours * 16)
        joint = stats(keys, size)
        slots = all_cells % size
        hours = slots // 256
        for naive in ([False] if pooled else [False, True]):
            root = blend(global_stats, PRIOR, naive)
            time = root if pooled else blend(hourly, root, naive)
            parents = np.repeat(time, 16, axis=0)
            met = blend(weather, parents, naive)[slots // 16]
            unit = blend(state, parents, naive)[hours * 16 + slots % 16]
            marginal = (met + unit) / 2
            combined = blend(joint, marginal[:size], naive)[slots]
            if pooled:
                weights["pooled_context"] = choose(combined)
            elif naive:
                weights["naive"] = choose(combined)
            else:
                raw = np.where(joint[1][:, None] > 0, joint[0], marginal)
                weights.update(joint=choose(combined), weather=choose(met), state=choose(unit),
                               marginal=choose(marginal), raw=choose(raw),
                               horizon=choose(time)[hours], support=joint[1])
    return weights


def predict(batch, ctx, weights):
    base = batch["LUG"].astype(float)
    correction = batch["direct"] - base
    slots = cell(ctx)
    return {k: base + weights[k][slots] * correction for k in ("joint", *CONTROLS)}


def breakdown(issue, ctx, predictions, errors, weights):
    day = issue // (24 * v2.data.HOUR)
    day -= day.min()
    result = {}
    shift = predictions["direct"] - predictions["LUG"]
    gain = errors["LUG"] - errors["direct"]
    extra = errors["direct"] - errors["joint"]
    for key, codes in ctx.items():
        groups = []
        for code in range(4):
            mask = codes == code
            count = mask.sum(axis=(1, 2))
            if not count.any():
                groups.append(None)
                continue
            rows = np.column_stack([count, (mask * gain).sum((1, 2)), (mask * extra).sum((1, 2))])
            sampled = v2.data.block_sums(rows, day, int(day.max()) + 1, 7, 2000, v2.SEED)
            good = sampled[:, 0] > 0
            intervals = [None, None]
            if day.max() >= 13 and good.sum() >= 1950:
                ratios = sampled[good, 1:] / sampled[good, :1]
                intervals = np.quantile(ratios, [.025, .975], axis=0).T.tolist()
            groups.append(dict(cells=int(count.sum()), issues=len(np.unique(issue[count > 0])),
                               fraction=float(mask.mean()), correction_kw=float(shift[mask].mean()),
                               abs_correction_kw=float(abs(shift[mask]).mean()),
                               weight=float(weights[mask].mean()), v2_kw=float(gain[mask].mean()),
                               v3_kw=float(extra[mask].mean()), v2_days7=intervals[0], v3_days7=intervals[1]))
        result[key] = groups
    return result


def score(issue, ctx, truth, predictions, weights):
    scores, errors, averages = {}, {}, {}
    for name, power in predictions.items():
        if power.shape != (len(issue), 5, 4) or not np.isfinite(power).all():
            raise ValueError(f"Invalid predictions for {name}")
        err = abs(truth[:, None, :] - power.astype(float))
        averages[name] = err.mean(axis=(1, 2))
        if name in ("LUG", "direct", "joint"):
            errors[name] = err
        scores[name] = dict(mae_kw=float(err.mean()), by_hour=err.mean((0, 1)).tolist(),
                            by_delay=err.mean((0, 2)).tolist())
    def contrasts(target, sources):
        return {k: v2.difference(issue, averages[k] - averages[target]) for k in sources}

    slots = cell(ctx)
    weight = weights["joint"][slots]
    support = weights["support"][slots]
    return dict(windows=len(issue), scores=scores, attribution=contrasts("direct", ("LUG", *ABLATIONS)),
                contrasts=contrasts("joint", BASELINES + CONTROLS),
                breakdown=breakdown(issue, ctx, predictions, errors, weight),
                weight_histogram=np.bincount((weight * 8).astype(int).ravel(), minlength=17).tolist(),
                unseen=float((support == 0).mean()), low_support=float((support < 128).mean()))


def decisions(farms, smoke):
    gates = dict(replace=BASELINES, full=BASELINES + CONTROLS)
    gates.update({key: (key,) for key in CONTROLS})
    result = {}
    for name, keys in gates.items():
        passed = []
        for farm, summary in farms.items():
            bounds = [summary["V2"]["contrasts"][k]["days7"] for k in keys]
            if not smoke and all(b is not None and b[0] > 0 for b in bounds):
                passed.append(farm)
        decision = "PASS" if len(passed) >= 2 else "STOP"
        result[name] = dict(farms=passed, decision="SMOKE" if smoke else decision)
    return result
