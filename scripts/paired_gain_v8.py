"""Cross-time calibration of signed, interval-averaged residual survival."""
import numpy as np
from scripts import paired_gain_v7 as v7
from scripts import latency_voi_step1_lib as data

BASE = v7.BASE + ("selective",)
CONTROLS = ("forced", "half", "cap", "no_direction", "no_tail", "average")
GROUPS = 16


def distribution(table, rated):
    """Return side mass and conditional average survival over the five increments."""
    grid = v7.ACTIONS[::2] * rated
    width = np.diff(grid, prepend=0)
    gross = table[..., 0].reshape(*table.shape[:-2], 5, 2)
    excess = table[..., 2].reshape(gross.shape)
    side = gross[..., 0, :] / grid[0]
    covered = gross - .5 * excess
    increment = np.diff(covered, axis=-2, prepend=0.)
    survival = increment / (width[:, None] * side[..., None, :])
    if not (np.isfinite(survival).all() and survival.min() >= -1e-9 and survival.max() <= 1 + 1e-9
            and np.diff(survival, axis=-2).max() <= 1e-9 and side.sum(-1).max() <= 1 + 1e-9):
        raise ValueError("Incoherent residual distribution")
    return side, survival.clip(0, 1)


def groups(side):
    _, hour, _, state, _, _ = np.indices(v7.DIMS).reshape(6, -1)
    negative = side[:, 1] > side[:, 0]
    return (2 * hour + (state != 0)) * 2 + negative


def calibrate(issue, cells, residual, table, rated):
    side, survival = distribution(table, rated)
    ids = cells.ravel()
    group = groups(side)[ids]
    origin = np.repeat(np.unique(issue, return_inverse=True)[1], 20)
    pairs = GROUPS * origin + group
    weight = 1. / np.bincount(pairs)[pairs]

    def total(values):
        return np.bincount(group, weights=weight * values, minlength=GROUPS)

    preferred = group % 2
    margin = abs(side[ids, 0] - side[ids, 1])
    signed = (1 - 2 * preferred) * residual.ravel()
    slope = (total(margin * np.sign(signed)) + 1.28) / (total(margin ** 2) + 1.28)
    grid = v7.ACTIONS[::2] * rated
    weights = np.diff(grid, prepend=0) / grid[-1]
    deficit = 1 - (survival * weights[:, None]).sum(axis=1)
    right = signed > 0
    actual = np.maximum(1 - signed / grid[-1], 0)
    scale = (total(right * actual) + 12.8) / (total(right * deficit[ids, preferred]) + 12.8)
    return np.column_stack([slope.clip(0, 1), scale.clip(.5, 2), total(np.ones_like(signed))])


def forward_folds(issue):
    blocks = np.array_split(np.unique(issue), 5)
    for block in blocks[1:]:
        fit = issue + 5 * data.HOUR <= block[0]
        if np.unique(issue[fit]).size < 5:
            raise ValueError("Insufficient mature prefix")
        yield fit, np.isin(issue, block)


def train(batch, truth, rated):
    issue = batch["issue"]
    residual = truth[:, None, :].astype(float) - batch["direct"]
    fitted = {}
    calibration, limits = [], []
    for i, (fit, hold) in enumerate(forward_folds(issue)):
        prefix = {k: v[fit] for k, v in batch.items() if k != "probs"}
        prefix["probs"] = {"LUG": batch["probs"]["LUG"][fit]}
        projection = v7.v6.signal(prefix, "response", rated)[2]
        ids = v7.slots(batch, {"response": projection}, rated, "response")
        table = v7.estimate(issue[fit], ids[fit], residual[fit], rated)[0]
        calibration.append(calibrate(issue[hold], ids[hold], residual[hold], table, rated))
        fitted[f"fold{i}"] = table
        limits.append([issue[fit].max() + 5 * data.HOUR, issue[hold].min(), issue[hold].max()])
    fitted["calibration"] = np.stack(calibration)
    fitted["limits"] = np.array(limits)
    return fitted


def surface(side, survival, parameters, rated):
    group = groups(side[0])
    slope, scale = parameters[group].T
    neutral = side.mean(axis=-1, keepdims=True)
    mass = neutral + (side - neutral) * slope[:, None]
    tail = np.maximum(0, 1 - (1 - survival) * scale[:, None, None])
    widths = np.diff(v7.ACTIONS[::2] * rated, prepend=0)
    change = (2 * mass[..., None, :] * tail - 1) * widths[:, None]
    value = change.cumsum(axis=-2).reshape(len(side), v7.CELLS, 10)
    return value, mass, tail


def actions(old, fitted, rated):
    folds = fitted["calibration"][..., :2]
    conservative = np.stack([np.quantile(folds[..., 0], .25, axis=0),
                             np.quantile(folds[..., 1], .75, axis=0)], axis=1)
    ones = np.ones_like(conservative)
    parameters = dict(raw=ones, calibrated=conservative, average=folds.mean(axis=0),
                      no_direction=np.column_stack([ones[:, 0], conservative[:, 1]]),
                      no_tail=np.column_stack([conservative[:, 0], ones[:, 1]]))
    side, survival = distribution(old["table_response"], rated)
    for arm, params in parameters.items():
        value, mass, tail = surface(side, survival, params, rated)
        score = value.min(axis=0).round(10)
        choice = np.argmax(score, axis=1)
        proposal = rated * v7.ACTIONS[choice]
        best = score.max(axis=1)
        action = np.where(best > 0, proposal, 0.)
        if arm == "raw":
            np.testing.assert_array_equal(action, old["selective"])
            np.testing.assert_array_equal(proposal, old["forced"])
        else:
            fitted[arm] = action
        if arm == "calibrated":
            fitted.update(forced=proposal, score=best, side=mass[0], survival=tail[0], value=value[0])
    fitted["half"] = old["selective"] / 2
    fitted["cap"] = np.clip(old["selective"], -.01 * rated, .01 * rated)


def score(issue, truth, predictions):
    errors, scores = {}, {}
    for k, forecast in predictions.items():
        if forecast.shape != (len(issue), 5, 4) or not np.isfinite(forecast).all():
            raise ValueError(f"Bad forecast {k}")
        loss = abs(truth[:, None, :].astype(float) - forecast)
        errors[k] = loss.mean(axis=(1, 2))
        scores[k] = dict(mae_kw=float(loss.mean()), by_hour=loss.mean(axis=(0, 1)).tolist(),
                         by_delay=loss.mean(axis=(0, 2)).tolist())
    contrasts = {k: v7.v2.difference(issue, errors[k] - errors["calibrated"]) for k in BASE + CONTROLS}
    return dict(windows=len(issue), scores=scores, contrasts=contrasts)


def decisions(farms, smoke):
    gates = dict(increment=("direct", "response", "selective", "forced"),
                 replace=BASE + ("forced", "half", "cap"), full=BASE + CONTROLS)
    gates.update({k: (k,) for k in CONTROLS})
    results = {}
    for name, keys in gates.items():
        passed = []
        for farm, meta in farms.items():
            bounds = [meta["V2"]["contrasts"][k]["days7"] for k in keys]
            if not smoke and all(b and b[0] > 0 for b in bounds):
                passed.append(farm)
        results[name] = dict(farms=passed, decision="SMOKE" if smoke else ("PASS" if len(passed) >= 2 else "STOP"))
    return results
