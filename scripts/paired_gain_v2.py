"""Paired forecast residuals and detached farm counts. All powers are kW."""
from __future__ import annotations

import numpy as np
from scripts import latency_voi_step1_lib as data

SEED = 2024
DELAYS = (6, 9, 12, 15, 18)
TAGS = tuple(f"d{d}" for d in DELAYS) + ("S_D",)
REFERENCES = ("LUG", "coverage", "paired", "unpaired")
MECHANISMS = ("solo", "repeat", "real", "projected")


def truncate(farm):
    fresh = farm["tables"][farm["vix"]["d6"]]
    old = farm["tables"][farm["vix"]["d15"]]
    support, _ = data.structural(old["age"])
    support[:, data.OFFSETS <= 0] = True
    cut = dict(fresh)
    for name in ("masks", "current"):
        cut[name] = np.where(support, fresh[name], 0.)
    farm["tables"][farm["vix"]["S_D"]] = cut


def lagged_context(farm, issue):
    # The roster of a historical window is itself known only after all targets mature.
    segments = farm["splits"].values()
    old = np.concatenate([s["issue"] for s in segments])
    idx = np.concatenate([s["idx"][:, -1] for s in segments])
    stamp, inverse, counts = np.unique(old, return_inverse=True, return_counts=True)
    context = np.full((len(issue), 2), np.nan, np.float32)
    wanted = issue - 6 * data.HOUR
    matched = np.isin(wanted, stamp)
    positions = np.searchsorted(stamp, wanted[matched])
    for j, col in enumerate((data.POWER, 0)):
        total = np.bincount(inverse, weights=farm["rows"][idx, col])
        context[matched, j] = total[positions] / counts[positions]
    return context


def complete(issue, turbines, units):
    keys = np.column_stack([issue, turbines])
    if len(np.unique(keys, axis=0)) != len(issue) or not np.isin(turbines, units).all():
        raise ValueError("Duplicate or unknown turbine")
    counts = np.unique(issue, return_counts=True)[1]
    return np.argsort(issue)[np.repeat(counts == len(units), counts)].reshape(-1, len(units))


def build(farm, sample, forecasts):
    issue = sample["issue"]
    data.check_keys(issue, sample["times"])
    idx = sample["idx"]
    last, prev = (farm["rows"][idx[:, i]] for i in (-1, -2))
    anchor = last[:, data.POWER]
    local = np.column_stack([anchor, last[:, 0], last[:, 6] - anchor, last[:, 7] - last[:, 0],
                             anchor - prev[:, data.POWER], last[:, 0] - prev[:, 0],
                             last[:, 2:4]])
    stations = np.column_stack([last[:, 8:20], lagged_context(farm, issue)])
    t = sample["hidx"][:, -1]
    tables = [farm["tables"][farm["vix"][tag]] for tag in TAGS[:forecasts["LG"].shape[1]]]
    bits = np.stack([tab["masks"][t, 6:10] > 0 for tab in tables], axis=1)
    speed = np.stack([tab["current"][t, 6:10] for tab in tables], axis=1)
    now = np.stack([tab["hist"][t] for tab in tables], axis=1)
    age = np.stack([tab["age"][t] for tab in tables], axis=1)
    return dict(issue=issue, turbines=sample["turbines"], local=local, stations=stations,
                bits=bits, speed=np.where(bits, speed, np.nan).astype(np.float32),
                now=now.astype(np.float32), age=age.astype(np.float32), **forecasts)


def design(batch, arm, rows=None):
    """Scenario-major blocks of four target hours, per window. No label inputs."""
    if rows is None:
        rows = slice(None)
    scenarios = list(range(len(DELAYS)))
    if batch["bits"].shape[1] == 6 and arm != "real":
        scenarios.append(0 if arm == "repeat" else 5)
    speed = batch["speed"][rows][:, scenarios]
    shape = speed.shape

    def repeat(values):
        return np.broadcast_to(values, shape)

    def broadcast(values):
        return np.broadcast_to(values[:, None, None, :], shape + (values.shape[-1],))

    age = repeat(batch["age"][rows][:, scenarios, None])
    now = repeat(batch["now"][rows][:, scenarios, None])
    shared = np.stack([repeat(np.arange(1, 5, dtype=np.float32)), age, speed, now,
                       speed - now, repeat(np.isfinite(speed).sum(-1, keepdims=True).astype(np.float32))], -1)
    features = [shared, broadcast(batch["stations"][rows])]
    if arm != "share":
        anchor = batch["local"][rows, 0, None, None]
        b = batch["LUG"][rows][:, scenarios]
        features.extend([broadcast(batch["local"][rows]), b[..., None], (b - anchor)[..., None],
                         np.broadcast_to(b[:, :, None, :], shape + (4,))])
        if arm != "solo":
            a = batch["LG"][rows][:, scenarios]
            gap = b - a
            features.extend([a[..., None], gap[..., None], np.abs(gap)[..., None],
                             np.broadcast_to(gap[:, :, None, :], shape + (4,))])
        if arm in ("unit", "assisted"):
            features.append(batch["direct"][rows][..., None])
        if arm == "assisted":
            features.append(batch["share"][rows])
    return np.concatenate(features, axis=-1).reshape(np.prod(shape), -1)


def train(x, y, path, smoke, share=False):
    import lightgbm as lgb
    if len(x) != y.size or not np.isfinite(y).all() or np.isinf(x).any():
        raise ValueError(f"Invalid inputs for {path.name}")
    params = dict(objective="regression" if share else "regression_l1", num_leaves=7,
                  min_data_in_leaf=10 if smoke else (50 if share else 200), learning_rate=.05,
                  num_threads=4, seed=SEED, deterministic=True, force_col_wise=True, verbosity=-1)
    model = lgb.train(params, lgb.Dataset(x, label=y.ravel()), num_boost_round=4 if smoke else 48)
    model.save_model(str(path))
    return model


def fit_residual(batch, truth, arm, folder, smoke):
    ref = "direct" if arm in ("unit", "assisted") else "LUG"
    base = batch[ref]
    if arm == "real":
        base = base[:, :5]
    elif arm == "repeat":
        base = base[:, [0, 1, 2, 3, 4, 0]]
    residual = truth[:, None, :] - base.astype(float)
    return train(design(batch, arm), residual, folder / f"{arm}.txt", smoke)


def correct(model, batch, arm):
    base = batch["direct" if arm in ("unit", "assisted") else "LUG"]
    delta = model.predict(design(batch, arm), num_threads=4).reshape(base.shape)
    return base + delta


def project(prediction, lg, lug):
    return np.clip(prediction, np.minimum(lg, lug), np.maximum(lg, lug))


def events(truth, anchor, rated):
    delta = truth - anchor[:, None]
    return (delta >= .3 * rated).astype(int) - (delta <= -.3 * rated).astype(int)


def fit_counts(batch, truth, rows, rated, folder, smoke):
    # Only the label requires a complete roster. Features are defined at any issue.
    label = events(truth, batch["local"][:, 0], rated)[rows]
    x = design(batch, "share", rows[:, 0])
    models = []
    for direction in (1, -1):
        fractions = (label == direction).mean(axis=1)
        y = np.repeat(fractions[:, None, :], 6, axis=1)
        models.append(train(x, y, folder / f"share_{direction}.txt", smoke, True))
    return models


def predict_counts(models, batch):
    x = design(batch, "share")
    scores = np.stack([model.predict(x, num_threads=4) for model in models], -1)
    scores = np.maximum(scores, 0.)
    scores /= np.maximum(scores.sum(axis=-1, keepdims=True), 1.)
    return scores.reshape(batch["LUG"].shape + (2,))


def difference(issue, delta):
    days = issue // (24 * data.HOUR)
    clusters = np.unique(issue, return_inverse=True)[1]
    stats = dict(mean_kw=float(delta.mean()))
    rows = np.column_stack([delta, np.ones(len(delta))])
    for name, idx, block in [("days7", days - days.min(), 7), ("issues8", clusters, 8)]:
        n = int(idx.max()) + 1
        stats[name] = None
        if n >= 2 * block:
            sums = data.block_sums(rows, idx, n, block, 2000, SEED)
            valid = sums[:, 1] > 0
            if valid.sum() >= 1950:
                stats[name] = np.quantile(sums[valid, 0] / sums[valid, 1], [.025, .975]).tolist()
    return stats


def score(batch, truth, predictions, rated, rows):
    anchor = batch["local"][:, 0]
    actual = events(truth, anchor, rated)
    change = truth.astype(float) - anchor[:, None]
    mask = np.broadcast_to((actual != 0)[:, None, :], batch["LG"].shape)
    scores, errors = {}, {}
    for name, power in predictions.items():
        if power.shape != mask.shape or not np.isfinite(power).all():
            raise ValueError(f"Invalid forecast: {name}")
        err = np.abs(power.astype(float) - truth[:, None, :])
        errors[name] = err.mean((1, 2))
        movement = power.astype(float) - anchor[:, None, None]
        alerts = (movement >= .3 * rated).astype(int) - (movement <= -.3 * rated).astype(int)
        matched = int(((alerts == actual[:, None, :]) & mask).sum())
        amplitude = np.abs(np.abs(movement) - np.abs(change[:, None, :]))
        scores[name] = dict(mae_kw=float(err.mean()), by_hour=err.mean((0, 1)).tolist(),
                            by_delay=err.mean((0, 2)).tolist(), jump_kw=float(err[mask].mean()) if mask.any() else None,
                            stable_kw=float(err[~mask].mean()) if (~mask).any() else None,
                            amplitude_kw=float(amplitude[mask].mean()) if mask.any() else None,
                            hits=matched, misses=int(mask.sum()) - matched,
                            false_alarms=int((alerts != 0).sum()) - matched)
    direct = {key: difference(batch["issue"], errors[key] - errors["direct"])
              for key in REFERENCES + MECHANISMS}
    result = dict(scores=scores, contrasts=direct, windows=len(truth), complete=len(rows),
                  events=int(mask.sum()), outside=float(np.mean(predictions["direct"] != predictions["projected"])))
    if "assisted" in predictions:
        result["group"] = {key: difference(batch["issue"], errors[key] - errors["assisted"])
                           for key in ("direct", "unit")}
        if len(rows):
            share = batch["share"][rows]
            if np.ptp(share, axis=1).max() > 1e-6:
                raise ValueError("Farm share varies across turbines at one issue")
            count = np.stack([(actual[rows] == d).sum(axis=1) for d in (1, -1)], axis=-1)
            gap = share[:, 0] * rows.shape[1] - count[:, None, :, :]
            result["count_mae"] = float(np.abs(gap).sum(-1).mean())
    return result


def decisions(farms, smoke):
    def positive(comp, keys):
        return all(comp[key]["days7"] and comp[key]["days7"][0] > 0 for key in keys)

    gate = {"replace": REFERENCES, "full": REFERENCES + MECHANISMS,
            "two_paths": ("solo",), "augmentation": ("repeat", "real"), "range": ("projected",)}
    passed = {name: [] for name in (*gate, "group")}
    for farm, report in farms.items():
        v = report["V2"]
        for name, keys in gate.items():
            if positive(v["contrasts"], keys):
                passed[name].append(farm)
        if report["group_status"] == "SCORED" and v["events"] and positive(v["group"], ("direct", "unit")):
            if v["scores"]["assisted"]["amplitude_kw"] < v["scores"]["direct"]["amplitude_kw"]:
                passed["group"].append(farm)
    return {k: dict(farms=[] if smoke else value,
                    decision="SMOKE" if smoke else ("PASS" if len(value) >= 2 else "STOP"))
            for k, value in passed.items()}
