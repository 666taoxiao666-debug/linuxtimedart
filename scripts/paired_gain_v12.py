"""Sequential comparison of signed MAE actions with strictly mature calibration."""
from __future__ import annotations

import numpy as np

from scripts import paired_gain_v9 as v9
from scripts import paired_gain_v11 as v11

ARMS = ("v11", "v12", "v13", "v14", "v15", "v16")
ACTIONS = np.repeat(v9.GRID, 2) * np.tile([1, -1], 5)


def reverse(ref, power, cells, p, label, policy, rated):
    """Fit the opposite tail with the same weather and maturity rules as the original."""
    q, _, sign = policy
    direction = sign[cells]
    error = ref["truth"][:, None, :] - power
    group = v9.contexts(direction, (cells // 15) % 3, p[..., 2] - p[..., 0], "dynamic")
    innovation = v9.coverage(error * direction, rated) - q[cells]
    drift = v9.agreement(*v9.history(ref["issue"], group, innovation))
    _, details = v11.replay(ref, power, cells, p, label, policy, drift, np.zeros_like(power), rated)
    return details["utility"]


def blocks(issue):
    order = np.argsort(issue, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(issue[order])) + 1)


def update(rows, hours, half, values):
    """Discount from maturity, including skipped hours. One input per origin."""
    state = np.zeros_like(values[0])
    last = hours[0]
    ready = hours + 5
    cursor = 0
    for step, current in enumerate(hours):
        state *= np.exp2((last - current) / half)
        while cursor < len(ready) and ready[cursor] <= current:
            state += values[cursor] * np.exp2((ready[cursor] - current) / half)
            cursor += 1
        yield rows[step], state
        last = current


def online(issue, features, target, widths):
    """Solve three nested models from one sequence of per-origin sufficient statistics."""
    dims = features.shape[-1]
    rows = blocks(issue)
    hours = (np.unique(issue) - issue.min()) / v9.HOUR
    joined = np.concatenate([features, target], axis=-1)
    stats = np.empty((len(rows), dims, joined.shape[-1]))
    for step, idx in enumerate(rows):
        x = features[idx].reshape(-1, dims)
        stats[step] = x.T @ joined[idx].reshape(len(x), -1) / len(x)
    output = np.empty((len(widths), *target.shape))
    regularizer = np.eye(dims) * 16
    for idx, state in update(rows, hours, 672., stats):
        matrix = state[:, :dims] + regularizer
        for j, k in enumerate(widths):
            beta = np.linalg.solve(matrix[:k, :k], state[:k, dims:])
            output[j, idx] = features[idx, :, :k] @ beta
    return output.clip(-.16, .16)


def design(ref, direct, lug, state, probabilities, margin, rated):
    """All predictions here were issued at the same time for the same delay and unit."""
    anchor = ref["anchor"].astype(float)[:, None] / rated
    level = direct / rated
    movement = np.tanh(5 * (level - anchor))
    horizon = np.broadcast_to(np.linspace(-1, 1, 4), direct.shape)
    terms = [np.ones_like(level), 2 * level - 1, movement, np.tanh((direct - lug) * 40 / rated),
             horizon, state == 1, state == 2, margin[..., 0], margin[..., 1],
             margin[..., -2], margin[..., -1]]
    widths = [len(terms)]
    winds = {name: p[..., 2] - p[..., 0] for name, p in probabilities.items()}
    net = winds["LUG"]
    stable = probabilities["LUG"][..., 1]
    terms.extend([net, 2 * stable - 1, net * movement, stable * movement, horizon * net])
    for key in ("L", "LG", "LU"):
        terms.append(np.tanh(4 * (net - winds[key])))
    widths.append(len(terms))
    terms.extend([np.exp(-abs(level) * 50), np.exp(-abs(1 - level) * 50),
                  np.exp(-abs(level) * 8), np.exp(-abs(1 - level) * 8),
                  np.tanh(15 * (level - level.mean(axis=-1, keepdims=True))),
                  np.tanh(12 * np.diff(level, axis=1, prepend=anchor))])
    for unit in range(21):
        terms.append(np.broadcast_to(ref["turbines"][:, None] == unit, level.shape))
    widths.append(len(terms))
    return np.stack(terms, axis=-1), widths


def choose(score, actions):
    rounded = score.round(10)
    pick = actions[rounded.argmax(axis=-1)]
    return np.where(rounded.max(axis=-1) > 0, pick, 0.), pick


def combine(issue, error, forecasts, scores, rated):
    rows = blocks(issue)
    hours = (np.unique(issue) - issue.min()) / v9.HOUR
    diff = abs(error[..., None]) - abs(error[..., None] - forecasts)
    votes = np.array([diff[idx].reshape(-1, 2, 2, len(ARMS) - 1).mean(axis=(0, 2)) for idx in rows])
    mixed = np.empty_like(scores[0])
    for idx, state in update(rows, hours, 336., votes):
        raw = np.exp((state - state.max(axis=1, keepdims=True)) / (.06 * rated))
        weights = np.repeat(raw / raw.sum(axis=1, keepdims=True), 2, axis=0)
        mixed[idx] = sum(score[idx] * weights[:, k, None] for k, score in enumerate(scores))
    return mixed


def replay(ref, direct, lug, cells, probabilities, sign, original, flipped, rated):
    main = np.where(sign[..., None] > 0, original, flipped)
    other = np.where(sign[..., None] > 0, flipped, original)
    surface = np.stack([main, other], axis=-1).reshape(*direct.shape, 10)
    output = {k: np.empty_like(direct) for name in ARMS for k in (name, name + "_force")}
    actions = ACTIONS * rated
    sizes = abs(actions)
    for d in range(5):
        base = direct[:, d]
        error = ref["truth"] - base
        expected = surface[:, d] / sizes
        actual = (abs(error[..., None]) - abs(error[..., None] - actions)) / sizes
        inputs, widths = design(ref, base, lug[:, d], (cells[:, d] // 15) % 3,
                                {k: v[:, d] for k, v in probabilities.items()}, expected, rated)
        correction = online(ref["issue"], inputs, actual - expected, widths)
        allowed = sign[:, d, :, None] * actions > 0
        restricted = np.where(allowed, surface[:, d], np.minimum(surface[:, d], 0.))
        scores = [restricted, surface[:, d], *((expected + correction).clip(-1, 1) * sizes)]
        # Only the original side is an executable forced action in V11.
        predictions = []
        for k, arm in enumerate(ARMS):
            if arm == "v16":
                score = combine(ref["issue"], error, np.stack(predictions, axis=-1), scores, rated)
            elif arm == "v11":
                score = np.where(allowed, surface[:, d], -np.inf)
            else:
                score = scores[k]
            action, forced = choose(score, actions)
            predictions.append(action)
            output[arm][:, d] = base + action
            output[arm + "_force"][:, d] = base + forced
    return output


def mature_selection(ref, forecasts, cutoff):
    ready = ref["issue"] + 5 * v9.HOUR <= cutoff
    if not ready.any():
        raise ValueError("No mature V1 origins")
    truth = ref["truth"][ready, None, :]
    mae = {k: float(abs(forecasts[k][ready] - truth).mean()) for k in ARMS}
    return dict(windows=int(ready.sum()), cutoff=int(cutoff), mae=mae)


def screen(results):
    best = ARMS[0]
    records = []
    for name in ARMS[1:]:
        gains = {farm: stats["mae"][best] - stats["mae"][name] for farm, stats in results.items()}
        average = float(np.mean(list(gains.values())))
        passed = average >= .1 and sum(g > 0 for g in gains.values()) >= 2 and min(gains.values()) >= -.15
        records.append(dict(model=name, previous=best, gains=gains, average=average, passed=passed))
        if passed:
            best = name
    return dict(selected=best, steps=records, plateau=not any(x["passed"] for x in records[-2:]))


def score(issue, truth, power, selected):
    loss = {key: abs(value - truth[:, None, :]).mean(axis=(1, 2)) for key, value in power.items()}
    stats = dict(windows=len(issue), origins=len(np.unique(issue)),
                 mae={k: float(v.mean()) for k, v in loss.items()})
    pairs = [(arm, other) for arm, previous in zip(ARMS[1:], ARMS) for other in ("v11", previous, arm + "_force")]
    pairs.extend((selected, other) for other in ("v11", "v10", "v9", "LUG", "direct", selected + "_force"))
    stats["gains"] = {a + "_vs_" + b: v9.v2.difference(issue, loss[b] - loss[a]) for a, b in dict.fromkeys(pairs)}
    return stats


def verdict(results, selected):
    improvements = []
    primary, replacement = [], []
    for farm, rec in results.items():
        def passes(other):
            item = rec["V2"]["gains"][selected + "_vs_" + other]
            return all(item[k] is not None and item[k][0] > 0 for k in ("days7", "issues8"))

        improvements.append(rec["V2"]["gains"][selected + "_vs_v11"]["mean_kw"])
        if passes("v11"):
            primary.append(farm)
            if all(passes(x) for x in ("LUG", "direct", "v9", "v10", selected + "_force")):
                replacement.append(farm)
    mean = float(np.mean(improvements))
    advance = mean >= .1 and min(improvements) > 0 and len(primary) >= 2
    return dict(mean=mean, primary=primary, replace=replacement, advance=advance,
                promote=advance and len(replacement) >= 2)
