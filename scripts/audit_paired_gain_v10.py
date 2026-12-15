"""Rebuild the V10 policy with discounted prefix normal equations and rescore each arm."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

RUN = "50a3de152eb5f1e91d968a464aee78682831b4f1"
SOURCE = {"smoke": "e93cf4f31d113024a0d51af156e074a2d0f2cfea15f27aee667631db617d7c24",
          "dev": "8c991e5c60b6fbc1f0cbaea0683c82572f219ed9d2f69d5a3dfe5ae87983823c"}
FIXED = ["free", "half", "ninth", "double"]
JOINT = FIXED + ["LUG", "direct", "response", "selective", "calibrated", "forced"]
OTHER = ["global_only", "no_weather", "no_state", "sign_only", "late", "binary", "no_drift"]


def prefix(hours, features, target, exposure, lag):
    """Rebuild all fits from closed-form origin sums, delay by delay."""
    times, ids = np.unique(hours, return_inverse=True)
    end = np.searchsorted(times + lag, times, side="right")
    result = np.empty_like(target)
    p = features.shape[-1]
    weight = np.exp2((times - times[0]) / 672.)
    ridge = 32 * np.exp2((times - times[0] - lag) / 672.)
    order = np.argsort(ids, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(ids[order])) + 1)
    for d in range(5):
        products = np.zeros((len(times) + 1, p, p + 1))
        x = features[:, d]
        for i, rows in enumerate(groups):
            w = exposure[rows, d].ravel()
            if w.sum() == 0:
                continue
            design = x[rows].reshape(-1, p)
            rhs = np.column_stack([design, target[rows, d].ravel()])
            products[i + 1] = (design.T * (w / w.sum())) @ rhs * weight[i]
        system = products.cumsum(axis=0)[end]
        normal = system[:, :, :p] + np.eye(p) * ridge[:, None, None]
        coef = np.linalg.solve(normal, system[:, :, p:])
        result[:, d] = (x @ coef[ids])[..., 0]
    return result


def reconstruct(hours, truth, base, cells, probabilities, policy, drift, rated, static=False):
    direction, support, charge = policy[:3]
    sign = direction[cells]
    q = support[cells].copy()
    if not static:
        q = np.clip(q + np.clip(drift, -.04, .04), 0, 1)
        for j in range(1, 5):
            q[..., j] = np.minimum(q[..., j], q[..., j - 1])
    steps = rated * np.array([0., .0025, .005, .01, .02, .04])
    shape = base.shape
    expected = np.zeros((*shape, 6))
    expected[..., 1:] = 2 * np.cumsum(q * np.diff(steps), axis=-1) - steps[1:]
    loss = np.zeros_like(expected)
    loss[..., 1:] = charge[cells]

    def choice(rate, force=False):
        score = np.round(expected - np.asarray(rate)[..., None] * loss, 10)
        if force:
            score[..., 0] = -np.inf
        return score.argmax(axis=-1)

    def power(level):
        return base + sign * steps[level]

    a, b = choice(2.), choice(0.)
    distance = abs(steps[b] - steps[a])
    safe = np.where(distance > 0., distance, 1.)

    def slope(array):
        flat = array.reshape(-1, 6)
        index = np.arange(len(flat))
        return (flat[index, b.ravel()] - flat[index, a.ravel()]).reshape(shape) / safe

    gross = slope(expected)
    penalty = slope(loss)
    reference = gross - .5 * penalty
    e = truth[:, None, :] - base
    actual = (abs(e - sign * steps[a]) - abs(e - sign * steps[b])) / safe
    _, h, sector, state, move, _ = np.unravel_index(cells, (6, 4, 3, 3, 3, 5))
    weather = probabilities[..., 2] - probabilities[..., 0]
    stable = probabilities[..., 1]
    blocks = [np.ones(shape), sign, (2 * h - 3) / 3, steps[a] / steps[5], steps[b] / steps[5],
              np.clip(10 * gross, -1, 1), np.clip(10 * penalty, 0, 1),
              weather, stable, sign * weather, sign * stable, state == 1, state == 2,
              sector - 1, move - 1, sign * (move - 1), (base - rated / 2) * (2 / rated) * sign]

    def learn(columns, lag=5, target=actual):
        x = np.stack([blocks[j] for j in columns], axis=-1)
        forecast = reference + prefix(hours, x, target - reference, distance, lag)
        forecast = np.clip(forecast, -1, 1)
        rate = np.full(shape, .5)
        active = distance > 0
        rate[active] = (gross[active] - forecast[active]) / penalty[active]
        return np.clip(rate, 0., 2.), forecast

    all_features = range(17)
    rate, forecast = learn(all_features)
    policy_power = power(choice(rate))
    if static:
        return policy_power
    forecasts = dict(dynamic=policy_power, free=power(b), double=power(a), ninth=power(choice(1.)),
                     half=power(choice(.5)), forced=power(choice(rate, True)),
                     binary=np.where(forecast > 0, power(b), power(a)))
    variants = {"global_only": (range(1), 5, actual), "no_weather": ([*range(7), *range(11, 17)], 5, actual),
                "no_state": (range(11), 5, actual), "late": (all_features, 173, actual),
                "sign_only": (all_features, 5, np.sign(actual))}
    for key, args in variants.items():
        multiplier, _ = learn(*args)
        forecasts[key] = power(choice(multiplier))
    forecasts["no_drift"] = reconstruct(hours, truth, base, cells, probabilities, policy, drift, rated, True)
    return forecasts, rate, (forecast + 1) / 2, (actual + 1) / 2, (reference + 1) / 2, distance


def diagnostics(lib, pred, issue, y, rated, weather, labels, rate, credibility, measured, cold, gap):
    base = pred["direct"]
    loss = {k: abs(y[:, None, :] - v) for k, v in pred.items()}
    arms = ("ninth", "free", "dynamic")
    actions = {k: np.round(abs(pred[k] - base), 7) for k in arms}
    no_charge = actions["free"]
    changed = actions["ninth"] != no_charge
    active = gap > 0
    days = issue // (24 * lib.HOUR)
    days -= days.min()
    win = loss["ninth"] - loss["free"]
    dynamic = loss["ninth"] - loss["dynamic"]
    release = loss["double"] - loss["free"]
    available = np.unique(issue)

    def mean(x):
        return float(x.mean())

    def group(mask, interval=False):
        mask = np.broadcast_to(mask, base.shape)
        subset = mask & active
        if not mask.any():
            return dict(n=0)
        row = dict(n=int(mask.sum()), origins=int(np.unique(issue[mask.any(axis=(1, 2))]).size),
                   nine_missed=mean(np.maximum(win, 0) * mask), nine_avoided=mean(np.maximum(-win, 0) * mask),
                   delta_10_9=mean(dynamic * mask), delta_10_free=mean((dynamic - win) * mask),
                   delta_10_no_weather=mean((loss["no_weather"] - loss["dynamic"]) * mask),
                   gain_from_direct={k: mean((loss["direct"] - loss[k])[mask]) for k in arms},
                   executed={k: mean(actions[k][mask] > 0) for k in arms},
                   frequency={k: mean(loss[k][mask] < loss["direct"][mask]) for k in arms},
                   affected=int(subset.sum()))
        if subset.any():
            w = gap[subset]
            row.update(penalty=mean(rate[subset]), at_zero=mean(rate[subset] < 1e-10),
                       at_two=mean(rate[subset] > 2 - 1e-10),
                       confidence=[float(np.average(x[subset], weights=w)) for x in (cold, credibility, measured)],
                       mse=[float(np.average((x[subset] - measured[subset]) ** 2, weights=w))
                            for x in (cold, credibility)],
                       counterfactual_kw=mean(release[subset]))
        if interval:
            for k, delta in [("nine", dynamic), ("free", dynamic - win), ("free_vs_9", win)]:
                ci = lib.intervals(days, 7, (delta * mask).mean(axis=(1, 2)))
                row["ci_" + k] = None if ci is None else ci.tolist()
        return row

    groups = {"all": group(True), "disagree": group(changed), "max": group(changed & (no_charge == .04 * rated), True)}
    for i, label in enumerate(["down", "stable", "up", "missing"]):
        groups[label] = group(labels[:, None, :] == i, True)
    for label, mask in [("expect_down", weather <= -.25), ("unclear", abs(weather) < .25),
                        ("expect_up", weather >= .25), ("raise", actions["dynamic"] > actions["ninth"]),
                        ("lower", actions["dynamic"] < actions["ninth"]),
                        ("released", active & (rate < 1e-10)),
                        ("middle", active & (rate >= 1e-10) & (rate <= 2 - 1e-10)),
                        ("guarded", active & (rate > 2 - 1e-10))]:
        groups[label] = group(mask, True)
    for h, split in enumerate(np.array_split(available, 4)):
        groups["h" + str(h + 1)] = group(np.arange(4) == h)
        groups["quarter" + str(h + 1)] = group(np.isin(issue, split)[:, None, None])
    return groups


def posthoc(lib, issue, y, pred, static, labels, rate, estimate, actual, gap):
    """Fixed-prediction contrasts. Includes unmatched wind labels in the totals."""
    e = y[:, None, :] - pred["direct"]
    delta = lambda k: pred[k] - pred["direct"]
    free, nine, ten = [delta(k) for k in ("free", "ninth", "dynamic")]
    old_static = abs(y[:, None, :] - static)
    new_static = abs(e - delta("no_drift"))
    drift9 = old_static - abs(e - nine)
    drift10 = new_static - abs(e - ten)
    benefit = abs(e - nine) - abs(e - free)
    wrong = np.maximum(-benefit, 0.) * (free * e <= 0)
    excess = np.maximum(-benefit, 0.) * (free * e > 0)
    contrasts = dict(drift9=drift9, drift10=drift10, adaptive_static=old_static - new_static,
                     adaptive_drift=abs(e - nine) - abs(e - ten), interaction=drift10 - drift9,
                     wrong=wrong, overshoot=excess, forgone=np.maximum(benefit, 0.))
    np.testing.assert_allclose(benefit, contrasts["forgone"] - wrong - excess)
    days = issue // (24 * lib.HOUR)
    groups = {"all": True}
    for i, key in enumerate(("down", "stable", "up", "missing")):
        groups[key] = labels[:, None, :] == i
    for i, chunk in enumerate(np.array_split(np.unique(issue), 4)):
        groups[f"q{i+1}"] = np.isin(issue, chunk)[:, None, None]
    result = {}
    for name, part in groups.items():
        row = {k: float((v * part).mean()) for k, v in contrasts.items()}
        if name == "all":
            for key in ("drift9", "drift10", "adaptive_static", "adaptive_drift", "interaction"):
                bounds = lib.intervals(days - days.min(), 7, contrasts[key].mean(axis=(1, 2)))
                row[key + "_ci"] = None if bounds is None else bounds.tolist()
        mask = (gap > 0) & (rate >= 2 - 1e-10) & part
        if mask.any():
            row["guarded_n"] = int(mask.sum())
            row["guarded_rate"] = [float(np.average(x[mask], weights=gap[mask])) for x in (estimate, actual)]
            row["guarded_vs_free"] = float(((abs(e - free) - abs(e - ten)) * mask).mean())
        result[name] = row
    return result


def verify(lib, audit, paths, ref, mode, farm, split, rated, temperature, original):
    file = Path(farm) / f"{split}.npz"

    def load(version, fields):
        with np.load(paths[version] / file) as data:
            for name in ["issue", "turbines"]:
                np.testing.assert_array_equal(ref[name], data[name])
            return {k: data[k] for k in fields}

    with np.load(paths[7] / farm / "policy.npz") as seven, np.load(paths[8] / farm / "policy.npz") as eight:
        policy = audit.reconstruct(seven, eight, rated)
    pred = load(4, ["LUG", "direct"])
    pred.update(load(6, ["response"]))
    pred.update(load(7, ["cells", "selective"]))
    pred.update(load(8, ["calibrated"]))
    cells = pred.pop("cells")
    pred = {k: v.astype(float) for k, v in pred.items()}
    p = load(5, ["LUG"])["LUG"].astype(float) ** (1 / np.array(temperature)[:, None])
    p /= p.sum(axis=-1, keepdims=True)
    weather = p[..., 2] - p[..., 0]
    issue = ref["issue"]
    hours = (issue - issue.min()) / lib.HOUR
    np.testing.assert_array_equal(issue + 5 * lib.HOUR, ref["times"][:, -1] + lib.HOUR)
    old = load(9, ["dynamic", "no_penalty", "drift", "static"])
    residual = (ref["truth"][:, None, :] - pred["direct"]) * policy[0][cells]
    _, drift, _ = audit.recompute(issue, residual, cells, weather, policy, rated, lib.HOUR)
    drift_error = audit.distance(drift, old["drift"])
    rebuilt, rate, estimate, actual, cold, gap = reconstruct(
        hours, ref["truth"], pred["direct"], cells, p, policy, drift, rated)
    stored = load(10, [*rebuilt, "penalty", "support"])
    rate_error = audit.distance(rate, stored.pop("penalty"))
    support_error = audit.distance(estimate, stored.pop("support"))
    power_error = max(audit.distance(v, stored[k]) for k, v in rebuilt.items())
    for k, v in [("ninth", "dynamic"), ("free", "no_penalty")]:
        np.testing.assert_array_equal(stored[k], old[v])
    pred.update(stored)
    score_error, passed = audit.scores(lib, issue, ref["truth"], pred, original)
    labels = load(5, ["labels"])["labels"]
    groups = diagnostics(lib, pred, issue, ref["truth"], rated, weather, labels, rate, estimate, actual, cold, gap)
    cross = posthoc(lib, issue, ref["truth"], pred, old["static"], labels, rate, estimate, actual, gap)
    print(mode, farm, split, "power/score/rate", power_error, score_error, rate_error, flush=True)
    return dict(drift_error=drift_error, rate_error=rate_error, support_error=support_error,
                power_error=power_error, score_error=score_error, passed=passed, groups=groups, posthoc=cross)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=list(SOURCE), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve(strict=True)))
    from scripts import audit_paired_gain_v2 as lib
    from scripts import audit_paired_gain_v9 as audit

    mode = args.mode
    paths = {i: args.logs / f"paired_gain_v{i}" / mode for i in range(4, 11)}
    receipt = lib.archive(paths[10])
    inputs = {"9": lib.archive(paths[9], SOURCE[mode])}
    previous = json.loads((paths[9] / "results.json").read_bytes())
    for k, item in previous["inputs"].items():
        inputs[k] = lib.archive(paths[int(k)], item["sha256"])
    result = json.loads((paths[10] / "results.json").read_bytes())
    lib.check(result["git"] == [RUN, False] and result["mode"] == mode, "run identity")
    lib.check(inputs == result["inputs"] and previous["protocol"] == result["protocol"], "source archive")
    meta = json.loads((paths[5] / "results.json").read_bytes())
    farms = {}
    for name, (_, rated) in lib.FARMS.items():
        temp = meta["farms"][name]["temperatures"]["LUG"]
        farms[name] = {}
        for split in ["V1", "V2"]:
            ref = lib.references(args.repo, args.logs / "X2/x2_91d4d20/a/A/keys", name, split, mode == "smoke")
            farms[name][split] = verify(lib, audit, paths, ref, mode, name, split, rated,
                                        temp, result["farms"][name][split])
    decisions = {}
    if mode == "dev":
        gates = {k: [k] for k in JOINT + OTHER}
        gates.update(fixed=FIXED, replace=JOINT, full=JOINT + OTHER)
        for k, arms in gates.items():
            passed = [f for f, v in farms.items() if set(arms).issubset(v["V2"]["passed"])]
            decisions[k] = dict(farms=passed, passed=len(passed) >= 2)
    lib.check(decisions == result["decisions"], "decision mismatch")
    output = dict(code=RUN, archive=receipt, inputs=inputs, decisions=decisions, farms=farms)
    file = paths[10].parent / f"{mode}_audit.json"
    file.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print(mode, lib.digest(file), receipt)


if __name__ == "__main__":
    main()
