"""Remove the part of the wind trend predictable from the original power path."""
from __future__ import annotations

import numpy as np
from scripts import paired_gain_v2 as v2

BASE = ("LUG", "direct", "joint", "split", "balanced", "tree")
CONTROLS = ("no_power", "unprojected", "flat", "no_state", "local", "no_U", "no_G", "uncalibrated")
GRID = np.arange(41) / 40


def reference(last):
    """Estimate a monotone farm curve from mature prefix observations only."""
    bins = np.floor(last[:, 0] * 2).astype(int)
    values, counts = np.unique(bins, return_counts=True)
    keys = values[counts >= 20]
    if len(keys) < 2:
        raise ValueError("Insufficient wind curve support")
    medians = [np.median(last[bins == k, 20]) for k in keys]
    return dict(wind=(keys / 2 + .25).tolist(), power=np.maximum.accumulate(medians).tolist(),
                rpm=float(np.quantile(last[:, 5], .95)))


def conditions(last, curve, rated):
    speed = last[:, 0]
    low, mid, high = np.interp([speed - 2, speed, speed + 2], curve["wind"], curve["power"])
    down = np.maximum(mid - low, .025 * rated)
    up = np.maximum(high - mid, .025 * rated)
    state = np.where((last[:, 5] < curve["rpm"] / 4) | (last[:, 4] >= 30), 1,
                     np.where(mid - last[:, 20] >= .2 * rated, 2, 0))
    return dict(state=state, sector=np.digitize(mid / rated, [.1, .9]), down=down, up=up)


def probabilities(raw, temperature):
    result = {}
    for key, t in temperature.items():
        p = raw[key].astype(float) ** (1 / np.array(t)[:, None])
        result[key] = p / p.sum(-1, keepdims=True)
    raw_joint = raw["LUG"].astype(float)
    result["raw"] = raw_joint / raw_joint.sum(-1, keepdims=True)
    return result


def design(batch, h, arm):
    last, prev = batch["last"], batch["prev"]
    wind, kw = last[:, 0], last[:, 20]
    local = [wind, kw, wind ** 2, kw ** 2, wind - prev[:, 0], kw - prev[:, 20],
             last[:, 7] - wind, last[:, 6] - kw]
    if arm != "no_state":
        local += [last[:, 4], last[:, 5], batch["state"] == 1, batch["state"] == 2]
    columns = [np.repeat(x, 5) for x in local]
    if arm != "no_power":
        old = batch["direct"][:, :, h].ravel()
        delta = old - np.repeat(kw, 5)
        columns += [old, old ** 2, delta, abs(delta), np.maximum(delta, 0) ** 2,
                    np.minimum(delta, 0) ** 2, batch["LUG"][:, :, h].ravel() - old]
    return np.column_stack(columns)


def project(x, y, params=None):
    if params is None:
        scale = x.std(axis=0)
        scale[scale < 1e-8] = 1
        mean = x.mean(axis=0)
        a = (x - mean) / scale
        gram = a.T @ a + .002 * len(a) * np.eye(x.shape[1])
        intercept = y.mean(axis=0)
        coef = np.linalg.solve(gram, a.T @ (y - intercept))
        params = dict(mean=mean.tolist(), scale=scale.tolist(), intercept=intercept.tolist(),
                      coef=coef.tolist())
    standardized = (x - params["mean"]) / params["scale"]
    return standardized @ params["coef"] + params["intercept"], params


def signal(batch, arm, rated, fitted=None):
    source = {"local": "L", "no_U": "LG", "no_G": "LU", "uncalibrated": "raw"}.get(arm, "LUG")
    prob = batch["probs"][source][..., ::2]
    projection = np.zeros_like(prob)
    params = []
    if arm != "unprojected":
        for h in range(4):
            x = design(batch, h, arm)
            y = prob[:, :, h].reshape(-1, 2)
            pred, model = project(x, y, None if fitted is None else fitted[h])
            params.append(model)
            projection[:, :, h] = pred.reshape(-1, 5, 2)
    gap = prob - projection
    down, up = batch["down"][:, None, None], batch["up"][:, None, None]
    if arm == "flat":
        down = up = .2 * rated
    z = up * gap[..., 1] - down * gap[..., 0]
    sector = np.zeros_like(batch["sector"]) if arm == "flat" else batch["sector"]
    state = np.zeros_like(batch["state"]) if arm == "no_state" else batch["state"]
    group = 9 * np.arange(4) + (3 * sector + state)[:, None, None]
    return z, np.broadcast_to(group, z.shape), params, (gap ** 2).mean(axis=-1)


def shrink(issue, group, z, residual, arm):
    stamps, inverse = np.unique(issue, return_inverse=True)
    index = inverse[:, None, None] * 36 + group
    support = np.bincount(index.ravel(), abs(z).ravel(), minlength=len(stamps) * 36)
    support = support.reshape(-1, 4, 3, 3)
    curves = []
    for beta in GRID:
        change = abs(residual - beta * z) - abs(residual)
        curves.append(np.bincount(group.ravel(), change.ravel(), minlength=36))
    curves = np.stack(curves, axis=-1).reshape(4, 3, 3, -1)
    loss = .1 * GRID ** 2
    levels = [(0, 1, 2), (1, 2)]
    if arm != "flat":
        levels.append((2,))
    if arm != "no_state":
        levels.append(())
    for axes in levels:
        volumes = support.sum(axis=tuple(i + 1 for i in axes), keepdims=True)
        total = volumes.sum(axis=0)[..., None]
        square = (volumes ** 2).sum(axis=0)[..., None]
        n = np.divide(total ** 2, square, out=np.zeros_like(total), where=square > 0)
        delta = curves.sum(axis=axes, keepdims=True)
        risk = np.divide(delta, total, out=np.zeros_like(delta), where=total > 0)
        loss = (128 * loss + n * risk) / (128 + n)
    best = GRID[np.argmin(loss, axis=-1)]
    return np.broadcast_to(best, (4, 3, 3)).ravel()


def fit(batch, rated, truth):
    params = {}
    residual = truth[:, None, :].astype(float) - batch["direct"]
    for arm in ("response", *CONTROLS):
        z, group, models, _ = signal(batch, arm, rated)
        beta = shrink(batch["issue"], group, z, residual, arm)
        params[arm] = dict(projection=models, beta=beta.tolist())
    return params


def predict(batch, rated, params):
    outputs, errors = {}, {}
    for arm, fitted in params.items():
        z, group, _, mse = signal(batch, arm, rated, fitted["projection"])
        outputs[arm] = batch["direct"] + np.take(fitted["beta"], group) * z
        if arm in ("response", "no_power"):
            errors[arm] = mse
    return outputs, errors


def score(batch, truth, predictions, mse):
    issue = batch["issue"]
    errors, scores = {}, {}
    for k, forecast in predictions.items():
        if forecast.shape != (len(issue), 5, 4) or not np.isfinite(forecast).all():
            raise ValueError(f"Bad forecast {k}")
        error = abs(truth[:, None, :].astype(float) - forecast)
        errors[k] = error.mean((1, 2))
        scores[k] = dict(mae_kw=float(error.mean()), by_hour=error.mean((0, 1)).tolist(),
                         by_delay=error.mean((0, 2)).tolist())
    contrasts = {k: v2.difference(issue, errors[k] - errors["response"]) for k in BASE + CONTROLS}
    overlap = v2.difference(issue, (mse["no_power"] - mse["response"]).mean((1, 2)))
    overlap["mse_difference"] = overlap.pop("mean_kw")
    overlap.update({k: float(v.mean()) for k, v in mse.items()})
    return dict(windows=len(issue), scores=scores, contrasts=contrasts, overlap=overlap)


def decisions(farms, smoke):
    gates = dict(increment=("direct", "balanced"), replace=BASE, full=BASE + CONTROLS)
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
