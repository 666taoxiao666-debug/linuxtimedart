"""Issue-time wind direction probabilities and balanced power corrections."""
from __future__ import annotations

import numpy as np
from scripts import paired_gain_v2 as v2
from scripts import latency_voi_step1_lib as data

SOURCES = ("L", "LU", "LG", "LUG")
BASE = ("LUG", "direct", "joint", "split", "tree")
CONTROLS = ("uncentered", "uniform", "absolute", "no_U", "no_G", "uncalibrated")
GRID = np.arange(41) / 80
TEMPERATURES = np.arange(12, 33) / 20


def wind_labels(sample, rows):
    """Supervision only. Find the first same-unit window containing each target hour."""
    issue, times, unit = (sample[k] for k in ("issue", "times", "turbines"))
    data.check_keys(issue, times)
    idx = sample["idx"]
    future = np.full(times.shape, np.nan)
    for turbine in np.unique(unit):
        order = np.flatnonzero(unit == turbine)
        order = order[np.argsort(issue[order])]
        targets = times[order]
        j = np.searchsorted(issue[order], targets)
        found = order[j.clip(max=len(order) - 1)]
        lag = (issue[found] - targets) // data.HOUR
        valid = (j < len(order)) & (lag >= 0) & (lag < idx.shape[1])
        indices = idx[found[valid], -1 - lag[valid]]
        np.testing.assert_allclose(rows[indices, data.POWER], sample["truth"][order][valid],
                                   rtol=0, atol=.001)
        i, h = np.where(valid)
        future[order[i], h] = rows[indices, 0]
    change = future - rows[idx[:, -1], 0, None]
    return np.where(np.isfinite(change), np.digitize(change, [-1, 1]), 3).astype(np.uint8)


def features(farm, sample, arm, delay=None):
    """One delay per window during fitting. Use the natural masks at inference."""
    idx = sample["idx"]
    rows = farm["rows"]
    last = rows[idx[:, -1]]
    power = last[:, data.POWER]
    wind = last[:, 0]
    local = [last[:, :8], power, last[:, 6] - power, last[:, 7] - wind]
    for lag in (1, 3, 6):
        past = rows[idx[:, -1 - lag]]
        local.extend([wind - past[:, 0], power - past[:, data.POWER]])
    if "U" in arm:
        local.append(last[:, 8:20])
    shared = np.column_stack(local)
    dynamic = []
    count = 1
    if "G" in arm:
        t = sample["hidx"][:, -1]
        tables = [farm["tables"][farm["vix"][f"d{d}"]] for d in v2.DELAYS]
        mask = np.stack([tab["masks"][t, 6:10] > 0 for tab in tables], axis=1)
        speed = np.stack([tab["current"][t, 6:10] for tab in tables], axis=1)
        now = np.stack([tab["hist"][t] for tab in tables], axis=1)[:, :, None]
        age = np.stack([tab["age"][t] for tab in tables], axis=1)[:, :, None]
        speed = np.where(mask, speed, np.nan)
        dynamic = [age, now, mask, speed, speed - now]
        if delay is None:
            count = len(tables)
        else:
            dynamic = [a[np.arange(len(t)), delay][:, None, :] for a in dynamic]
    width = shared.shape[1]
    x = np.empty((len(idx), count, 4, width + 1 + len(dynamic)), np.float32)
    x[..., :width] = shared[:, None, None, :]
    x[..., width] = np.arange(1, 5)
    for j, column in enumerate(dynamic, width + 1):
        x[..., j] = column
    return x.reshape(-1, x.shape[-1])


def train(farm, sample, labels, smoke):
    import lightgbm as lgb
    params = dict(objective="multiclass", num_class=3, num_leaves=15, learning_rate=.06,
                  num_threads=4, deterministic=True, force_col_wise=True, seed=v2.SEED,
                  min_data_in_leaf=10 if smoke else 100, verbosity=-1)
    valid = labels.ravel() < 3
    delay = np.random.default_rng(v2.SEED).integers(len(v2.DELAYS), size=len(labels))
    models = {}
    for arm in SOURCES:
        x = features(farm, sample, arm, delay)
        dataset = lgb.Dataset(x[valid], label=labels.ravel()[valid])
        models[arm] = lgb.train(params, dataset, num_boost_round=5 if smoke else 64)
        del dataset, x
    return models


def probabilities(models, farm, sample):
    result = {}
    for arm, model in models.items():
        x = features(farm, sample, arm)
        p = model.predict(x, num_threads=4).reshape(len(sample["issue"]), -1, 4, 3)
        result[arm] = np.broadcast_to(p, (len(p), 5, 4, 3)).astype(np.float32)
    return result


def temper(p, temperature):
    weights = p.astype(float) ** (1 / np.asarray(temperature)[..., None])
    return weights / weights.sum(axis=-1, keepdims=True)


def temperatures(raw, labels):
    onehot = np.eye(4)[labels][:, None, :, :3]
    valid = labels < 3
    if not valid.any(axis=0).all():
        raise ValueError("Missing calibration targets")
    fitted = {}
    for arm, p in raw.items():
        loss = []
        for t in TEMPERATURES:
            brier = ((temper(p, t) - onehot) ** 2).sum(axis=(1, 3))
            loss.append((brier * valid).sum(axis=0))
        fitted[arm] = TEMPERATURES[np.argmin(loss, axis=0)].tolist()
    return fitted


def context(direct, anchor, rated):
    load = np.digitize(anchor / rated, [.1, .9])[:, None, None]
    return 2 * (3 * np.arange(4) + load) + (direct > anchor[:, None, None])


def signal(raw, calibrated, arm, cell, center=None):
    source = {"no_U": "LG", "no_G": "LU"}.get(arm, "LUG")
    prob = raw if arm == "uncalibrated" else calibrated
    joint, local = prob[source].astype(float), prob["L"].astype(float)
    s = joint[..., 2] - joint[..., 0]
    if arm != "absolute":
        s -= local[..., 2] - local[..., 0]
    q = (3 * joint.max(axis=-1) - 1) / 2
    if arm == "uniform":
        q = np.ones_like(q)
    if center is None:
        center = np.zeros(24)
        if arm != "uncentered":
            num = np.bincount(cell.ravel(), (q * s).ravel(), minlength=24)
            den = np.bincount(cell.ravel(), q.ravel(), minlength=24)
            np.divide(num, den, out=center, where=den > 0)
    return q * (s - np.asarray(center)[cell]), center


def slopes(issue, group, kw, residual):
    """Shrink MAE curves by effective issue support before minimizing."""
    stamps, inverse = np.unique(issue, return_inverse=True)
    index = inverse[:, None, None] * 12 + group
    support = np.bincount(index.ravel(), abs(kw).ravel(), minlength=len(stamps) * 12)
    support = support.reshape(-1, 4, 3)
    curves = []
    for beta in GRID:
        change = abs(residual - beta * kw) - abs(residual)
        curves.append(np.bincount(group.ravel(), change.ravel(), minlength=12))
    curves = np.stack(curves, axis=-1).reshape(4, 3, -1)
    loss = .1 * GRID ** 2
    for axes in ((0, 1), (1,), ()):
        volumes = support.sum(axis=tuple(i + 1 for i in axes), keepdims=True)
        total = volumes.sum(axis=0)[..., None]
        square = (volumes ** 2).sum(axis=0)[..., None]
        n = np.divide(total ** 2, square, out=np.zeros_like(total), where=square > 0)
        delta = curves.sum(axis=axes, keepdims=True)
        risk = np.divide(delta, total, out=np.zeros_like(delta), where=total > 0)
        loss = (128 * loss + n * risk) / (128 + n)
    return GRID[np.argmin(loss, axis=-1)].ravel()


def correction(raw, temperatures_by_arm, direct, anchor, rated, *, fitted=None, training=None):
    if (training is None) == (fitted is None):
        raise ValueError("Supply training targets or frozen parameters")
    probs = {k: temper(v, temperatures_by_arm[k]) for k, v in raw.items()}
    cell = context(direct, anchor, rated)
    params, pred = {}, {}
    for arm in ("balanced", *CONTROLS):
        center = None if fitted is None else fitted[arm]["center"]
        z, center = signal(raw, probs, arm, cell, center)
        if training is not None:
            residual = training["truth"][:, None, :] - direct
            beta = slopes(training["issue"], cell // 2, rated * z, residual)
            params[arm] = dict(center=center.tolist(), beta=beta.tolist())
        else:
            beta = np.asarray(fitted[arm]["beta"])
            pred[arm] = direct + rated * beta[cell // 2] * z
    return params if training is not None else (pred, probs)


def wind_score(p, labels):
    valid = np.broadcast_to(labels[:, None, :] < 3, p.shape[:-1])
    y = np.eye(4)[labels][:, None, :, :3]
    correct = p.argmax(axis=-1) == labels[:, None, :]
    confidence = p.max(axis=-1)
    brier = ((p - y) ** 2).sum(axis=-1)
    nll = -(np.log(p) * y).sum(axis=-1)
    bins = np.minimum((10 * confidence).astype(int), 9)
    reliability = []
    for j in range(10):
        m = (bins == j) & valid
        if m.any():
            reliability.append(dict(bin=j, count=int(m.sum()), confidence=float(confidence[m].mean()),
                                    accuracy=float(correct[m].mean())))
    ece = sum(r["count"] * abs(r["confidence"] - r["accuracy"]) for r in reliability) / valid.sum()
    by_hour = []
    for h in range(4):
        m = valid[..., h]
        by_hour.append(dict(brier=float(brier[..., h][m].mean()), accuracy=float(correct[..., h][m].mean())))
    return (dict(brier=float(brier[valid].mean()), accuracy=float(correct[valid].mean()),
                 logloss=float(nll[valid].mean()), ece=float(ece), bins=reliability, by_hour=by_hour),
            np.where(valid, brier, 0.).sum(axis=(1, 2)))


def wind_difference(issue, amount, count):
    day = issue // (24 * data.HOUR)
    origins = np.unique(issue, return_inverse=True)[1]
    totals = np.column_stack([amount, count])
    stats = dict(mean=float(amount.sum() / count.sum()))
    for name, idx, block in [("days7", day - day.min(), 7), ("issues8", origins, 8)]:
        size = int(idx.max()) + 1
        stats[name] = None
        if size >= 2 * block:
            sums = data.block_sums(totals, idx, size, block, 2000, v2.SEED)
            valid = sums[:, 1] > 0
            if valid.sum() >= 1950:
                stats[name] = np.quantile(sums[valid, 0] / sums[valid, 1], [.025, .975]).tolist()
    return stats


def score(sample, predictions, probs, raw, labels):
    issue = sample["issue"]
    truth = sample["truth"][:, None, :].astype(float)
    scores, errors, wind, brier = {}, {}, {}, {}
    for k, forecast in predictions.items():
        if forecast.shape != (len(issue), 5, 4) or not np.isfinite(forecast).all():
            raise ValueError(f"Bad power forecast {k}")
        loss = abs(truth - forecast)
        errors[k] = loss.mean((1, 2))
        scores[k] = dict(mae_kw=float(loss.mean()), by_hour=loss.mean((0, 1)).tolist(),
                         by_delay=loss.mean((0, 2)).tolist())
    contrasts = {k: v2.difference(issue, errors[k] - errors["balanced"]) for k in BASE + CONTROLS}
    for arm, p in dict(probs, raw=temper(raw["LUG"], 1)).items():
        wind[arm], brier[arm] = wind_score(p, labels)
    counts = (labels < 3).sum(axis=1) * len(v2.DELAYS)
    gaps = {k: wind_difference(issue, brier[k] - brier["LUG"], counts) for k in ("L", "LU", "LG", "raw")}
    return dict(windows=len(issue), wind_matched=int((labels < 3).sum()), scores=scores,
                contrasts=contrasts, wind=wind, brier_gaps=gaps)


def decisions(results, smoke):
    rules = dict(direction=("L", "LU", "LG"), calibration=("raw",), replace=BASE, full=BASE + CONTROLS)
    rules.update({k: (k,) for k in CONTROLS})
    verdict = {}
    for name, keys in rules.items():
        table = "brier_gaps" if name in ("direction", "calibration") else "contrasts"
        passed = []
        for farm, report in results.items():
            limits = [report["V2"][table][k]["days7"] for k in keys]
            if not smoke and all(b and b[0] > 0 for b in limits):
                passed.append(farm)
        verdict[name] = dict(farms=passed, decision="SMOKE" if smoke else ("PASS" if len(passed) >= 2 else "STOP"))
    return verdict
