"""Two-sided absolute-error calibration on frozen development predictions."""
from __future__ import annotations

import numpy as np

from scripts import paired_gain_v2 as v2
from scripts import paired_gain_v3 as v3

BASE = ("LUG", "direct", "solo", "joint", "tree")
CONTROLS = ("veto", "positive", "signed3", "shared", "no_sign", "no_weather", "naive")
DIMS = (4, 2, 4, 4, 4, 3)  # GFS, sign, hour, station change, load, correction size
GRID = v3.GRID
PRIOR = np.stack([.2 * GRID, .1 * GRID ** 2])


def slots(batch, rated):
    correction = batch["direct"] - batch["LUG"]
    size = np.digitize(abs(correction) / rated, [.005, .015])
    return np.ravel_multi_index((batch["gfs"], (correction > 0).astype(int), batch["hour"],
                                 batch["wind"], batch["load"], size), DIMS)


def terms(residual, shift, amplitude):
    distance = amplitude * abs(shift)
    direction = np.sign(residual * shift) * np.minimum(distance, abs(residual))
    cost = np.maximum(distance - abs(residual), 0.)
    return direction, cost


def select(curves, positive=False):
    direction, cost = curves[:, 0], curves[:, 1]
    gains = direction - cost
    if positive:
        return v3.choose(-gains)
    weights = np.concatenate([GRID, -GRID[1:]])
    both = np.column_stack([gains, (-direction - cost)[:, 1:]])
    priority = np.argsort(abs(weights - 1), kind="stable")
    return weights[priority[np.argmax(both[:, priority], axis=1)]]


class CurveTable:
    """Aggregate raw curves once, then compute support anew at each coarser resolution."""
    def __init__(self, index, size, batch, truth):
        self.index = index.ravel()
        base = batch["LUG"].astype(float)
        residual = (truth[:, None, :] - base).ravel()
        shift = (batch["direct"] - base).ravel()
        if not np.isfinite(residual).all() or not np.isfinite(shift).all():
            raise ValueError("Invalid calibration input")
        self.exposure = abs(shift)
        inverse = np.unique(batch["issue"], return_inverse=True)[1]
        self.origins = np.repeat(inverse, base.shape[1] * base.shape[2])
        self.sums = np.zeros((size, 2, len(GRID)))
        for j, a in enumerate(GRID):
            direction, cost = terms(residual, shift, a)
            self.sums[:, 0, j] = np.bincount(self.index, direction, minlength=size)
            self.sums[:, 1, j] = np.bincount(self.index, cost, minlength=size)
        self.cache = {}

    def stats(self, mapping):
        key = mapping.tobytes()
        if key not in self.cache:
            ids = mapping[self.index]
            n = int(mapping.max()) + 1
            groups, inverse = np.unique(self.origins * n + ids, return_inverse=True)
            issue_mass = np.bincount(inverse, self.exposure)
            mass = np.bincount(groups % n, issue_mass, minlength=n)
            squares = np.bincount(groups % n, issue_mass ** 2, minlength=n)
            support = np.divide(mass ** 2, squares, out=np.zeros(n), where=squares > 0)
            counts = np.bincount(ids, minlength=n)
            counts[mass == 0] = 0
            sums = np.zeros((n, 2, len(GRID)))
            np.add.at(sums, mapping, self.sums)
            means = sums / np.where(mass > 0, mass, 1.)[:, None, None]
            self.cache[key] = means, support, counts
        return self.cache[key]

    def shrink(self, mapping, parent, naive=False):
        means, support, counts = self.stats(mapping)
        n = counts if naive else support
        ratio = n[mapping, None, None] / (128. + n[mapping, None, None])
        return ratio * means[mapping] + (1 - ratio) * parent


def signed_third(batch, truth):
    # Identical V3 hierarchy, also permit the mirror of each positive correction.
    table = CurveTable(v3.cell(batch), 1024, batch, truth)
    cells = np.arange(1024)
    root = table.shrink(np.zeros_like(cells), PRIOR)
    hourly = table.shrink(cells // 256, root)
    met = table.shrink(cells // 16, hourly)
    state = table.shrink(cells // 256 * 16 + cells % 16, hourly)
    curves = table.shrink(cells, (met + state) / 2)
    return select(curves), select(curves, positive=True)


def fit(batch, truth, rated):
    ids = np.arange(np.prod(DIMS))
    table = CurveTable(slots(batch, rated), len(ids), batch, truth)
    gfs, sign, hour, wind, load, size = np.unravel_index(ids, DIMS)
    weights = {}
    for arm in ("split", "shared", "no_sign", "no_weather", "naive"):
        naive = arm == "naive"
        group = gfs * 2 + sign
        station = wind
        if arm == "no_sign":
            group = gfs
        if arm == "no_weather":
            group = sign
            station = np.zeros_like(wind)
        root = table.shrink(np.zeros_like(ids), PRIOR, naive)
        broad = table.shrink(group, root, naive)
        marginal = [table.shrink(group * 4 + x, broad, naive) for x in (hour, station, load)]
        parent = np.mean(marginal, axis=0)
        if arm != "shared":
            size_hour = hour * 3 + size
            scale = table.shrink(size_hour, root, naive)
            cost = table.shrink(size_hour * 4 + load, scale, naive)
            parent[:, 1] = cost[:, 1]
        fine = ((group * 4 + hour) * 4 + station) * 12 + load * 3 + size
        curves = table.shrink(fine, parent, naive)
        weights[arm] = select(curves)
        if arm == "split":
            weights["positive"] = select(curves, positive=True)
            weights["veto"] = np.maximum(0., weights[arm])
            weights["support"] = table.stats(fine)[1]
    weights["signed3"], weights["replay3"] = signed_third(batch, truth)
    return weights


def predict(batch, weights, rated):
    base = batch["LUG"].astype(float)
    shift = batch["direct"] - base
    cell = slots(batch, rated)
    old = v3.cell(batch)
    np.testing.assert_array_equal(batch["joint"], base + weights["replay3"][old] * shift)
    preds = {k: batch[k] for k in BASE}
    for k in ("split", *CONTROLS):
        idx = old if k == "signed3" else cell
        preds[k] = base + weights[k][idx] * shift
    return preds


def direction_summary(mask, residual, shift, new, previous):
    if not mask.any():
        return None
    e, c, d = residual[mask], shift[mask], new[mask]
    good = e * c > 0
    wrong = e * c < 0
    flipped = c * d < 0
    gain = abs(e) - abs(e - c)
    extra = abs(e - c) - abs(e - d)
    recovery = np.where(flipped, abs(e) - abs(e - d), 0.)
    right_kw = np.where(good, abs(c), 0.)
    wrong_kw = np.where(wrong, abs(c), 0.)
    zero_kw = np.where(e == 0, abs(c), 0.)
    overshoot = 2 * np.maximum(0., right_kw - abs(e))
    np.testing.assert_allclose(right_kw - wrong_kw - zero_kw - overshoot, gain, atol=1e-9)
    return dict(cells=int(mask.sum()), wrong=float(wrong.mean()), wrong_kw=float(wrong_kw.mean()),
                right_kw=float(right_kw.mean()), zero_kw=float(zero_kw.mean()),
                overshoot_kw=float(overshoot.mean()), v2_kw=float(gain.mean()),
                vs_v2_kw=float(extra.mean()), vs_v3_kw=float((abs(e - previous[mask]) - abs(e - d)).mean()),
                flips=int(flipped.sum()), zeros=int(((d == 0) & (c != 0)).sum()),
                corrected=int((flipped & wrong).sum()), spoiled=int((flipped & good).sum()),
                still_wrong=float((e * d < 0).mean()),
                flip_benefit_kw=float(np.maximum(recovery, 0.).mean()),
                flip_harm_kw=float(np.minimum(recovery, 0.).mean()),
                vs_veto_kw=float(recovery.mean()), flip_only_kw=float(recovery[flipped].mean()) if flipped.any() else None)


def score(batch, truth, preds):
    scores, errors = {}, {}
    for k, forecast in preds.items():
        if forecast.shape != (len(truth), 5, 4) or not np.isfinite(forecast).all():
            raise ValueError(f"Invalid prediction {k}")
        error = abs(truth[:, None, :] - forecast.astype(float))
        errors[k] = error.mean((1, 2))
        scores[k] = dict(mae_kw=float(error.mean()), by_hour=error.mean((0, 1)).tolist(),
                         by_delay=error.mean((0, 2)).tolist())
    contrasts = {k: v2.difference(batch["issue"], errors[k] - errors["split"]) for k in BASE + CONTROLS}
    base = preds["LUG"].astype(float)
    shift = preds["direct"] - base
    masks = {"all": np.ones_like(shift, bool)}
    for name in ("gfs", "wind", "hour"):
        for j in range(4):
            mask = batch[name] == j
            masks[f"{name}{j}"] = mask
            if name == "gfs":
                masks[f"{name}{j}_up"] = mask & (shift > 0)
                masks[f"{name}{j}_down"] = mask & (shift < 0)
    summary = {k: direction_summary(m, truth[:, None, :] - base, shift, preds["split"] - base,
                                    preds["joint"] - base) for k, m in masks.items()}
    return dict(windows=len(truth), scores=scores, contrasts=contrasts, groups=summary)


def decisions(farms, smoke):
    gates = dict(replace=BASE, reversal=("veto", "positive"), full=BASE + CONTROLS)
    gates.update({k: (k,) for k in CONTROLS[2:]})
    result = {}
    for name, keys in gates.items():
        passed = []
        for farm, report in farms.items():
            bounds = [report["V2"]["contrasts"][k]["days7"] for k in keys]
            if not smoke and all(b and b[0] > 0 for b in bounds):
                passed.append(farm)
        result[name] = dict(farms=passed, decision="SMOKE" if smoke else ("PASS" if len(passed) >= 2 else "STOP"))
    return result
