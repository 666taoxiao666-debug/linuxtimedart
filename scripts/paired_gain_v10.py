"""Learn a conditional penalty from the incremental MAE of relaxing a risk charge."""
from __future__ import annotations

import numpy as np
from scripts import paired_gain_v9 as v9

FIXED = ("free", "half", "ninth", "double")
JOINT = (*FIXED, "LUG", "direct", "response", "selective", "calibrated", "forced")
CONTROLS = ("global_only", "no_weather", "no_state", "sign_only", "late", "binary", "no_drift")


def fit_online(issue, features, target, distance, lag=5):
    """One independent discounted regression per release delay. All labels mature together."""
    times, order, counts = np.unique(issue, return_counts=True, return_inverse=True)
    rows = np.split(np.argsort(order, kind="stable"), counts.cumsum()[:-1])
    hours = (times - times[0]) / v9.HOUR
    dim = features.shape[-1]
    gram = np.zeros((features.shape[1], dim, dim))
    moment = np.zeros((features.shape[1], dim, 1))
    output = np.empty_like(distance, dtype=float)
    eye = np.eye(dim) * 32
    cursor = 0
    previous = hours[0]
    for i, now in enumerate(hours):
        decay = np.exp2((previous - now) / 672)
        gram *= decay
        moment *= decay
        while cursor < len(hours) and hours[cursor] + lag <= now:
            idx = rows[cursor]
            weight = distance[idx]
            volume = weight.sum(axis=(0, 2), keepdims=True)
            weight = weight / np.where(volume > 0, volume, 1.)
            weight *= np.exp2((hours[cursor] + lag - now) / 672)
            x = features[idx]
            weighted = x * weight[..., None]
            gram += np.einsum("ndhi,ndhj->dij", weighted, x)
            moment[:, :, 0] += np.einsum("ndhi,ndh->di", weighted, target[idx])
            cursor += 1
        beta = np.linalg.solve(gram + eye, moment)
        output[rows[i]] = np.einsum("ndhi,di->ndh", features[rows[i]], beta[:, :, 0])
        previous = now
    return output


def price(gross, cost, estimate):
    """Return the charge multiple that gives the estimated edge between the two endpoints."""
    ratio = np.full_like(gross, .5)
    np.divide(gross - estimate, cost, out=ratio, where=cost > 0)
    return ratio.clip(0, 2)


def replay(issue, truth, base, cells, weather, stable, policy, drift, rated, static=False):
    prior, charges, sign = policy
    q = prior[cells]
    if not static:
        q = np.minimum.accumulate((q + drift.clip(-.04, .04)).clip(0, 1), axis=-1)
    direction = sign[cells]
    widths = np.diff(v9.GRID * rated, prepend=0)
    gross = np.cumsum((2 * q - 1) * widths, axis=-1)
    cost = charges[cells]
    amplitudes = np.r_[0., v9.GRID * rated]

    def select(multiplier, force=False):
        scores = (gross - cost * np.asarray(multiplier)[..., None]).round(10)
        best = scores.argmax(axis=-1) + 1
        return best if force else np.where(scores.max(axis=-1) > 0, best, 0)

    def power(level):
        return base + direction * amplitudes[level]

    low = select(2.)
    high = select(0.)
    distance = abs(amplitudes[high] - amplitudes[low])

    def per_kw(value):
        return np.divide(value, distance, out=np.zeros_like(distance), where=distance > 0)

    def spread(surface):
        full = np.concatenate((np.zeros_like(base[..., None]), surface), axis=-1)
        pair = np.take_along_axis(full, np.stack((low, high), axis=-1), axis=-1)
        return per_kw(pair[..., 1] - pair[..., 0])

    g, c = spread(gross), spread(cost)
    if np.any((distance > 0) & (c <= 0)):
        raise ValueError("Disagreeing endpoints must identify a positive uncertainty spread")
    prior_gain = g - .5 * c
    observed = truth[:, None, :]
    realized = per_kw(abs(observed - power(low)) - abs(observed - power(high)))
    common = [np.ones_like(g), direction, np.broadcast_to(np.linspace(-1., 1., 4), g.shape),
              amplitudes[low] / amplitudes[-1], amplitudes[high] / amplitudes[-1],
              (10 * g).clip(-1, 1), (10 * c).clip(0, 1)]
    met = [weather, stable, direction * weather, direction * stable]
    state = (cells // 15) % 3
    sector = (cells // 45) % 3 - 1
    move = (cells // 5) % 3 - 1
    operation = [state == 1, state == 2, sector, move, direction * move,
                 direction * (2 * base / rated - 1)]
    features = np.stack(common + met + operation, axis=-1)
    target = realized - prior_gain
    estimate = (prior_gain + fit_online(issue, features, target, distance)).clip(-1, 1)
    penalty = price(g, c, estimate)
    adaptive = power(select(penalty))
    if static:
        return adaptive

    forecasts = dict(dynamic=adaptive, forced=power(select(penalty, force=True)),
                     free=power(high), half=power(select(.5)), ninth=power(select(1.)),
                     double=power(low), binary=np.where(estimate > 0, power(high), power(low)))

    def ablate(x, y=target, lag=5):
        net = (prior_gain + fit_online(issue, x, y, distance, lag)).clip(-1, 1)
        return power(select(price(g, c, net)))

    forecasts.update(global_only=ablate(features[..., :1]),
                     no_weather=ablate(np.stack(common + operation, axis=-1)),
                     no_state=ablate(np.stack(common + met, axis=-1)),
                     sign_only=ablate(features, np.sign(realized) - prior_gain),
                     late=ablate(features, lag=173))
    forecasts["no_drift"] = replay(issue, truth, base, cells, weather, stable, policy, drift,
                                   rated, static=True)
    return forecasts, penalty, (estimate + 1) / 2


def decisions(results, smoke):
    if smoke:
        return {}
    tests = {k: (k,) for k in (*JOINT, *CONTROLS)}
    tests.update(fixed=FIXED, replace=JOINT, full=(*JOINT, *CONTROLS))
    verdict = {}
    for name, required in tests.items():
        passed = []
        for farm, summary in results.items():
            intervals = [summary["V2"]["gains"][k]["days7"] for k in required]
            if all(bounds and bounds[0] > 0 for bounds in intervals):
                passed.append(farm)
        verdict[name] = dict(farms=passed, passed=len(passed) >= 2)
    return verdict
