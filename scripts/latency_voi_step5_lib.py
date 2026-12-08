"""Frozen Step 5 decisions, paired sufficient statistics and moving-block inference."""
import numpy as np

from scripts import latency_voi_step2_lib as S
from scripts import latency_voi_step2b_lib as B


def static_weight(segments, points, cutoff, kw):
    xx = xy = 0.
    n = 0
    for split in ("B2", "B3"):
        seg = segments[split]
        _, group = np.unique(seg["issue"], return_inverse=True)
        for h in range(seg["y"].shape[1]):
            lg, lug = points[split][:, h].T
            y = seg["y"][:, h]
            good = ((seg["due"][:, h] <= cutoff) & (seg["issue"] < cutoff)
                    & np.isfinite(lg) & np.isfinite(lug) & np.isfinite(y))
            ids = group[good]
            count = np.bincount(ids)
            take = count >= 2
            cap = count[take] * kw
            x = np.bincount(ids, weights=(lug[good] - lg[good]))[take] / cap
            e = np.bincount(ids, weights=(y[good] - lg[good]))[take] / cap
            xx += float(x @ x)
            xy += float(x @ e)
            n += len(x)
    w = float(np.clip(xy / xx, 0, 1)) if n >= 20 and xx > 1e-12 else .5
    return dict(weight_LUG=w, keys=n, sum_xx=xx, sum_xy=xy, cutoff=int(cutoff))


def calibrated(issue, due, truth, distributions, eligible, weights):
    """One independent ACI per distribution blend, cold-started at the split boundary."""
    state = S.Feedback()
    state.alpha = np.full(len(weights), .1)
    bounds = np.full((len(issue), len(weights), 2), np.nan)
    for i, now in enumerate(issue):
        state.mature(now, truth)
        if eligible[i]:
            lg, lug = distributions[:, i]
            S.require(np.isfinite([lg, lug]).all() and (np.diff([lg, lug], axis=1) >= 0).all()
                      and due[i] > now, "Invalid forecast distribution or maturity")
            for j, w in enumerate(weights):
                bounds[i, j] = S.interval((1 - w) * lg + w * lug, state.alpha[j])
            state.enqueue(due[i], now, bounds[i], i)
    return bounds


def blend_cell(geo, pts, delay, fit, original, weight):
    g = geo.field
    out = np.full((*original.shape[:2], 2, 2), np.nan)
    for h, model in enumerate(fit["models"]):
        sources = []
        for arm in ("LG", "LUG"):
            q = [B.curves(model[role], arm, pts[s][:, h], geo.segment[s]["unit"],
                          g.bits[s][delay][:, h], g.unit_kw)
                 for s, role in (("B3", "history"), (g.split, "deployment"))]
            dist, _, _, digest = B.scenarios(geo, h, delay, *q)
            S.require(digest == fit["templates"][h][B.ARMS.index(arm)], "B3 template changed")
            sources.append(dist)
        source_bounds = original[:, h, 1:3]
        eligible = np.isfinite(original[:, h]).all(axis=(1, 2))
        result = calibrated(g.schedule, g.due[:, h], g.y[:, h], np.asarray(sources), eligible,
                            [weight, .5, 0., 1.])
        S.require(np.allclose(result[:, 2:], source_bounds, atol=1e-8, rtol=0, equal_nan=True),
                  "Independent LG/LUG replay differs from issued endpoints")
        out[:, h] = result[:, :2]
    return out


def score(bounds, truth, capacity, valid):
    lo, hi = bounds[..., 0], bounds[..., 1]
    S.require(bounds.shape == (*truth.shape, 2) and valid.shape == truth.shape
              and np.isfinite(bounds[valid]).all() and (lo[valid] <= hi[valid]).all()
              and np.isfinite(truth[valid]).all() and (capacity[valid.any(axis=1)] > 0).all(),
              "Invalid common decision support")
    def pin(action, tau):
        error = truth - action
        return tau * np.maximum(error, 0) + (1 - tau) * np.maximum(-error, 0)
    cap = np.maximum(1., capacity[:, None])
    lower, upper = pin(lo, .05) / cap, pin(hi, .95) / cap
    base = B.metric(bounds, truth, cap)
    S.require(np.allclose(20 * (lower + upper)[valid], base[..., 0][valid], rtol=2e-12, atol=1e-12),
              "Tail losses do not reconstruct interval score")
    values = np.stack((lower, upper, base[..., 0], base[..., 1], base[..., 2]), axis=-1)
    return np.where(valid[..., None], values, 0).sum(axis=1)


def block_means(issue, counts, sums, rule, days):
    """Generate the same circular blocks for every contrast; prefix counts avoid huge gathered arrays."""
    if days:
        days_utc = issue // (24 * S.HOUR)
        ids = days_utc - days_utc[0]
        count = np.bincount(ids, weights=counts)
        data = np.zeros((len(count), *sums.shape[1:]))
        np.add.at(data, ids, sums)
        block, minimum = rule["days"], rule["min_days"]
    else:
        use = counts > 0
        count, data = counts[use], sums[use]
        block, minimum = rule["issues"], rule["min_issues"]
    if np.count_nonzero(count) < minimum:
        return None
    n = len(count)
    full, tail = divmod(n, block)
    rng = np.random.default_rng(rule["seed"])
    rows = []
    for offset in range(0, rule["replicates"], 64):
        size = min(64, rule["replicates"] - offset)
        starts = rng.integers(n, size=(size, full + bool(tail)))
        # Count block starts/ends then integrate on a duplicated circular timeline.
        frequencies = np.zeros((size, n + block + 1), dtype=int)
        seq = np.arange(size)[:, None]
        np.add.at(frequencies, (seq, starts), 1)
        np.add.at(frequencies, (seq, starts[:, :full] + block), -1)
        if tail:
            np.add.at(frequencies, (seq[:, 0], starts[:, -1] + tail), -1)
        weights = np.cumsum(frequencies[:, :-1], axis=1)
        weights[:, :block] += weights[:, n:]
        weights = weights[:, :n].astype(float)
        den = weights @ count
        selected = den > 0
        values = weights[selected] @ data.reshape(n, -1)
        rows.append((values / den[selected, None]).reshape((-1,) + data.shape[1:]))
    return np.concatenate(rows)


def report(issue, counts, sums, arms, backbones, delays, metrics, rule):
    """sums[issue, backbone, delay, arm, metric] already average the seeds."""
    S.require(np.isfinite(sums).all() and np.all(sums[counts == 0] == 0), "Corrupt paired sums")
    if counts.sum() == 0:
        return dict(keys=0, gate=None)
    point = sums.sum(axis=0, keepdims=True) / counts.sum()
    reps = {label: block_means(issue, counts, sums, rule, by_day)
            for label, by_day in (("days7", True), ("issues8", False))}
    def with_mean(a):
        return np.concatenate([a, a.mean(axis=2, keepdims=True)], axis=2)
    point = with_mean(point)
    reps = {k: with_mean(v) if v is not None else None for k, v in reps.items()}
    def describe(fn):
        result = {"mean": fn(point)[0].tolist()}
        for label, draws in reps.items():
            result[label] = (np.quantile(fn(draws), rule["ci"], axis=0).tolist()
                             if draws is not None and len(draws) >= 1950 else None)
        return result
    contrasts = {}
    for method in ("full", "pre_static", "pre_equal"):
        if method not in arms:
            continue
        j = arms.index(method)
        for i, ref in enumerate(arms):
            if ref != method:
                contrasts[ref + "-" + method] = describe(lambda v: v[..., i, :] - v[..., j, :])
    lg, lug = arms.index("LG"), arms.index("LUG")
    def recovery(v):
        return v[..., lg, :2] - v[..., lug, :2]
    curves = dict(station=describe(recovery),
                  incremental_station=describe(lambda v: recovery(v) - recovery(v)[:, :, :1]),
                  delay=describe(lambda v: v[..., :2] - v[:, :, :1, :, :2]))
    flags = []
    if "pre_static" in arms:
        for b in range(len(backbones)):
            checks = []
            for arm in ("post_equal", "pre_equal", "LUG", "full", "local_conformal"):
                bounds = contrasts[arm + "-pre_static"]["days7"]
                cov = point[0, b, -1, :, metrics.index("coverage")]
                if abs(cov[arms.index("pre_static")] - .9) > max(.015, abs(cov[arms.index(arm)] - .9)) + 1e-8:
                    checks.append(False)
                else:
                    checks.append(None if bounds is None else bounds[0][b][-1][metrics.index("normalized_IS")] > 0)
            flags.append(False if False in checks else None if None in checks else True)
    return dict(keys=int(counts.sum()), backbones=backbones, delays=[*delays, "mean"], arms=arms,
                metrics=metrics, means=point[0].tolist(), contrasts=contrasts, curves=curves,
                draws={k: len(v) if v is not None else 0 for k, v in reps.items()},
                pass_by_backbone=flags, gate=(False if False in flags else True if flags and None not in flags else None))
