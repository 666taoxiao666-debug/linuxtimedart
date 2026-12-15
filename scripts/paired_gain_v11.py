"""Joint MAE decisions from weather-conditioned distributions of mature power residuals."""
from __future__ import annotations

import numpy as np

from scripts import paired_gain_v9 as v9

PRIMARY = ("tenth", "ninth", "free", "pooled", "forced")
CONTROLS = ("unit_weight", "hard", "no_cost", "repeat", "no_drift")


def matched(issue, turbines):
    """A witness at s+4..7 contains all four targets and is mature by s+12."""
    ok = np.zeros(len(issue), bool)
    for turbine in np.unique(turbines):
        rows = np.flatnonzero(turbines == turbine)
        stamps = np.sort(issue[rows])
        first = stamps.searchsorted(issue[rows] + 4 * v9.HOUR)
        after = stamps.searchsorted(issue[rows] + 7 * v9.HOUR, side="right")
        ok[rows] = first < after
    return ok


class History:
    """One vote per observed origin and context, per delay. Rows may be out of order."""

    def __init__(self, issue, group, valid):
        stamps, origin = np.unique(issue, return_inverse=True)
        self.hours = (stamps - stamps[0]) / v9.HOUR
        self.groups = int(group.max()) + 1
        self.index = origin[:, None] * self.groups + group
        self.valid = valid
        self.flat = self.index[valid]
        self.size = len(stamps) * self.groups
        self.count = np.bincount(self.flat, minlength=self.size).clip(min=1)

    def total(self, values):
        columns = values.shape[-1]
        rows = values[self.valid]
        votes = np.empty((self.size, columns))
        for j in range(columns):
            votes[:, j] = np.bincount(self.flat, rows[:, j], minlength=self.size) / self.count
        votes = votes.reshape(-1, self.groups, columns)
        snapshots = np.empty_like(votes)
        accum = np.zeros_like(votes[0])
        previous = self.hours[0]
        cursor = 0
        ready = self.hours + 12
        for i, now in enumerate(self.hours):
            accum *= np.exp2((previous - now) / 672.)
            while cursor < len(ready) and ready[cursor] <= now:
                accum += votes[cursor] * np.exp2((ready[cursor] - now) / 672.)
                cursor += 1
            snapshots[i] = accum
            previous = now
        return snapshots.reshape(-1, columns)[self.index]


def anchor(q, drift, grid):
    support = (q + np.clip(drift, -.04, .04)).clip(0, 1)
    margin = 2 * np.minimum.accumulate(support, axis=-1) - 1
    return np.cumsum(margin * np.diff(grid, prepend=0.), axis=-1) / grid


def scenarios(history, label, probability, realized, base, static):
    """Integrate each action's upside, downside and inherited expectation separately."""
    hard = np.eye(3)[probability.argmax(axis=-1)]
    indicator = np.eye(4)[label][..., :3]
    moments = np.concatenate([np.maximum(realized, 0), np.maximum(-realized, 0), base, static], axis=-1)
    classified = (indicator[..., None] * moments[..., None, :]).reshape(*label.shape, -1)
    totals = history.total(np.concatenate([probability, hard, indicator, classified], axis=-1))
    counts = totals[..., 6:9, None]
    mass = counts.sum(axis=-2)
    denom = np.where(mass > 0, mass, 1.)
    sums = totals[..., 9:].reshape(*label.shape, 3, 20)
    pooled = sums.sum(axis=-2)
    contrast = (sums - counts * (pooled / denom)[..., None, :]) / (counts + 24)
    gain, cost, prior, cold = np.split(contrast, 4, axis=-1)
    total_gain, total_cost, original, frozen = np.split(pooled, 4, axis=-1)
    common = (total_gain - total_cost - original) / (mass + 128)
    no_drift = (total_gain - total_cost - frozen) / (mass + 128)
    soft_delta = probability - totals[..., :3] / denom
    hard_delta = hard - totals[..., 3:6] / denom
    net = gain - cost - prior
    mixed = np.sum(soft_delta[..., None] * net, axis=-2)
    point = np.sum(hard_delta[..., None] * net, axis=-2)
    upside = np.sum(soft_delta[..., None] * (gain - prior), axis=-2)
    stationary = np.sum(soft_delta[..., None] * (gain - cost - cold), axis=-2)
    return common, no_drift, mixed, point, upside, stationary


def confidence(history, contrasts, leftover):
    """Score previously issued contrasts against their own subsequently realized targets."""
    square = np.mean(contrasts ** 2, axis=-1)
    cross = np.mean(contrasts * leftover, axis=-1)
    numerator, volume = np.split(history.total(np.concatenate([cross, square], axis=-1)), 2, axis=-1)
    return (numerator / (4 + volume)).clip(0, 1)


def replay(ref, baseline, cells, probability, label, policy, drift, penalty, rated):
    q, charge, sign = policy
    grid = v9.GRID * rated
    witness = matched(ref["issue"], ref["turbines"])
    valid = witness[:, None] & (label < 3)
    result = {name: np.empty_like(baseline, dtype=float)
              for name in ("dynamic", "pooled", "forced", *CONTROLS)}
    diagnostics = {"eligible": valid, "alpha": np.empty_like(baseline, dtype=float)}
    for name in ("common", "mixed", "utility"):
        diagnostics[name] = np.empty((*cells.shape, 5))
    for delay in range(5):
        cell = cells[:, delay]
        direction = sign[cell]
        state = (cell // 15) % 3
        group = 6 * (np.arange(4) // 2) + 3 * (direction < 0) + state
        history = History(ref["issue"], group, valid)
        residual = direction * (ref["truth"] - baseline[:, delay])
        realized = (abs(residual[..., None]) - abs(residual[..., None] - grid)) / grid
        base = anchor(q[cell], drift[:, delay], grid)
        static = anchor(q[cell], 0., grid)
        common, cold, mixed, point, upside, stationary = scenarios(
            history, label, probability[:, delay], realized, base, static)
        contrasts = np.stack([mixed, point, upside, stationary], axis=-2)
        target = realized - base - common
        leftover = np.stack([target, target, target, realized - static - cold], axis=-2)
        alpha = confidence(history, contrasts, leftover)
        adjustments = alpha[..., None] * contrasts
        for name, values in (("alpha", alpha[..., 0]), ("common", common), ("mixed", mixed)):
            diagnostics[name][:, delay] = values

        def choose(name, adjustment, prior=base, cost=0., force=False):
            utility = (grid * (prior + adjustment.clip(-.08, .08)).clip(-1, 1) - cost).round(10)
            if name == "dynamic":
                diagnostics["utility"][:, delay] = utility
            action = direction * grid[utility.argmax(axis=-1)]
            if not force:
                action = np.where(utility.max(axis=-1) > 0, action, 0.)
            result[name][:, delay] = baseline[:, delay] + action

        joint = common + adjustments[..., 0, :]
        choose("dynamic", joint)
        choose("forced", joint, force=True)
        choose("pooled", common)
        choose("unit_weight", common + mixed)
        choose("hard", common + adjustments[..., 1, :])
        choose("no_cost", common + adjustments[..., 2, :])
        choose("no_drift", cold + adjustments[..., 3, :], prior=static)
        choose("repeat", joint, cost=penalty[:, delay, :, None] * charge[cell])
    return result, diagnostics


def decisions(results, smoke):
    if smoke:
        return {}
    replace = (*PRIMARY, *v9.BASE)
    full = (*replace, *CONTROLS)
    targets = {name: (name,) for name in full}
    targets.update(joint=PRIMARY, replace=replace, full=full)
    verdict = {}
    for name, arms in targets.items():
        passed = []
        for farm, record in results.items():
            intervals = [record["V2"]["gains"][k]["days7"] for k in arms]
            if all(ci is not None and ci[0] > 0 for ci in intervals):
                passed.append(farm)
        verdict[name] = dict(farms=passed, passed=len(passed) >= 2)
    return verdict
