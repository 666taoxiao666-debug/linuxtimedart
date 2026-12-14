"""Block-stable, cost-aware power actions on frozen wind projections."""
from __future__ import annotations

import numpy as np
from scripts import paired_gain_v2 as v2
from scripts import paired_gain_v6 as v6

BASE = ("LUG", "direct", "joint", "split", "balanced", "response", "tree")
CONTROLS = ("forced", "mean", "fixed", "aligned", "ignore_wrong", "ignore_excess", "no_state", "local")
DIMS = (6, 4, 3, 3, 3, 5)
CELLS = int(np.prod(DIMS))
ACTIONS = np.array([1, -1, 2, -2, 4, -4, 8, -8, 16, -16]) / 400


def slots(batch, projections, rated, arm):
    z, _, _, _ = v6.signal(batch, arm, rated, projections[arm])
    strength = np.digitize(abs(z) / rated, [.015, .06]) + 3 * (z >= 0)
    p = batch["probs"]["L" if arm == "local" else "LUG"]
    weather = np.where(p[..., 0] >= .7, 3, np.where(p[..., 2] >= .7, 4, p.argmax(axis=-1)))
    move = batch["direct"] - batch["last"][:, None, None, 20]
    direction = np.digitize(move / rated, [-.03, .03])
    sector = batch["sector"][:, None, None]
    state = batch["state"][:, None, None] if arm != "no_state" else 0
    return np.ravel_multi_index((strength, np.arange(4), sector, state, direction, weather), DIMS)


def components(error, action):
    """Right-direction exposure, wrong/tie cost, overshoot, and realized positive gain."""
    right = np.where(error * action > 0, abs(action), 0.)
    wrong = abs(action) - right
    excess = 2 * np.maximum(right - abs(error), 0.)
    return right, wrong, excess, np.maximum(right - excess, 0.)


def levels():
    strength, hour, sector, state, move, weather = np.indices(DIMS).reshape(6, -1)
    joint = strength * 4 + hour
    operating = joint * 9 + sector * 3 + state
    forecast = joint * 15 + move * 5 + weather
    return strength, joint, operating, forecast, np.arange(CELLS)


def support_by_block(mapping, cells, origin, blocks):
    """Squared counts after grouping all same-issue units, delays and horizons."""
    group = mapping[cells]
    size = int(mapping.max()) + 1
    pairs, counts = np.unique(origin * size + group, return_counts=True)
    index = blocks[pairs // size] * size + pairs % size
    return np.bincount(index, weights=counts.astype(float) ** 2, minlength=5 * size).reshape(5, size)


def estimate(issue, cells, residual, rated):
    stamps, index = np.unique(issue, return_inverse=True)
    if len(stamps) < 5:
        raise ValueError("Need at least five origins")
    blocks = np.empty(len(stamps), int)
    for i, chunk in enumerate(np.array_split(np.arange(len(stamps)), 5)):
        blocks[chunk] = i
    cells = cells.ravel()
    origin = np.repeat(index, 20)
    error = residual.ravel()
    ids = blocks[origin] * CELLS + cells
    counts = np.bincount(ids, minlength=5 * CELLS).reshape(5, CELLS)
    actions = ACTIONS * rated
    sums = np.empty((5, CELLS, len(actions), 4))
    for j, action in enumerate(actions):
        for k, values in enumerate(components(error, action)):
            totals = np.bincount(ids, values, minlength=5 * CELLS)
            sums[:, :, j, k] = totals.reshape(5, CELLS)
    # Uniform residual prior over [-rated/2, rated/2].
    half = abs(actions) / 2
    excess = actions ** 2 / rated
    prior = np.stack([half, half, excess, half - .75 * excess], axis=-1)
    tables = levels()
    squares = [support_by_block(m, cells, origin, blocks) for m in tables]
    result = []
    for omit in (-1, 0, 1, 2, 3, 4):
        keep = np.arange(5) != omit
        fine = sums[keep].sum(axis=0)
        volume = counts[keep].sum(axis=0)

        def shrink(level, parent):
            mapping = tables[level]
            square = squares[level][keep].sum(axis=0)
            n = np.bincount(mapping, volume)
            eff = np.divide(n ** 2, square, out=np.zeros_like(n), where=square > 0)
            totals = np.zeros((len(n), len(actions), 4))
            np.add.at(totals, mapping, fine)
            avg = totals / np.maximum(n, 1)[:, None, None]
            weight = (eff / (eff + 128))[mapping, None, None]
            return parent + weight * (avg[mapping] - parent)

        broad = shrink(1, shrink(0, prior))
        pooled = (shrink(2, broad) + shrink(3, broad)) / 2
        result.append(shrink(4, pooled))
    return np.array(result)


def choose(table, rated, arm):
    actions = ACTIONS * rated
    right, wrong, excess, _ = np.moveaxis(table, -1, 0)
    profit = right - wrong - excess
    if arm == "ignore_wrong":
        profit = right - excess
    if arm == "ignore_excess":
        profit = right - wrong
    score = profit[0].copy() if arm == "mean" else profit.min(axis=0)
    if arm == "fixed":
        score[:, abs(ACTIONS) != .01] = -np.inf
    if arm == "aligned":
        sign = levels()[0] >= 3
        score[sign[:, None] != (actions > 0)] = -np.inf
    score = score.round(10)
    winner = score.argmax(axis=1)
    top = score[np.arange(len(score)), winner]
    suggested = actions[winner]
    applied = suggested if arm == "forced" else np.where(top > 0, suggested, 0.)
    return applied, top, table[0, np.arange(len(score)), winner]


def train(batch, projections, rated, truth):
    residual = truth[:, None, :].astype(float) - batch["direct"]
    fitted = {}
    for arm in ("response", "no_state", "local"):
        cells = slots(batch, projections, rated, arm)
        table = estimate(batch["issue"], cells, residual, rated)
        choices = ("selective", *CONTROLS[:-2]) if arm == "response" else (arm,)
        for name in choices:
            fitted[name], score, stats = choose(table, rated, name)
            if name == "selective":
                fitted["score"], fitted["stats"] = score, stats
        fitted["table_" + arm] = table
    return fitted


def predict(batch, projections, rated, fitted):
    cells = {k: slots(batch, projections, rated, k) for k in ("response", "no_state", "local")}
    result = {}
    for k in ("selective", *CONTROLS):
        index = cells[k] if k in ("no_state", "local") else cells["response"]
        result[k] = batch["direct"] + fitted[k][index]
    return result, cells["response"]


def score(batch, truth, predictions):
    issue = batch["issue"]
    errors, scores = {}, {}
    for k, forecast in predictions.items():
        if forecast.shape != (len(issue), 5, 4) or not np.isfinite(forecast).all():
            raise ValueError(f"Bad forecast {k}")
        error = abs(truth[:, None, :].astype(float) - forecast)
        errors[k] = error.mean((1, 2))
        scores[k] = dict(mae_kw=float(error.mean()), by_hour=error.mean((0, 1)).tolist(),
                         by_delay=error.mean((0, 2)).tolist())
    contrasts = {k: v2.difference(issue, errors[k] - errors["selective"]) for k in BASE + CONTROLS}
    return dict(windows=len(issue), scores=scores, contrasts=contrasts)


def decisions(farms, smoke):
    gates = dict(increment=("direct", "response", "forced"), replace=BASE + ("forced",), full=BASE + CONTROLS)
    gates.update({k: (k,) for k in CONTROLS})
    results = {}
    for k, controls in gates.items():
        passed = []
        for name, report in farms.items():
            limits = [report["V2"]["contrasts"][c]["days7"] for c in controls]
            if not smoke and all(b and b[0] > 0 for b in limits):
                passed.append(name)
        results[k] = dict(farms=passed, decision="SMOKE" if smoke else ("PASS" if len(passed) >= 2 else "STOP"))
    return results
