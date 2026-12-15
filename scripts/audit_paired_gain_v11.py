"""Independent prefix-sum audit of joint weather decisions, scoring and attribution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

RUN = "6693971f1dd3addfd26876cb63aca34d0140d289"
PIN = {"smoke": "85c6f0de1d56129f20e70f619653d56b5647c3b810a3fa927a843f0225eb973a",
       "dev": "114f24449307e26537927af7e72d1f4c2d8285e16176342b3ea239024f034295"}
ARMS = ["dynamic", "forced", "repeat", "unit_weight", "hard", "no_cost", "pooled", "no_drift"]


def witness(lib, ref, labels):
    seen = set(zip(ref["turbines"], ref["issue"]))
    ok = [any((u, t + h * lib.HOUR) in seen for h in range(4, 8)) for u, t in zip(ref["turbines"], ref["issue"])]
    return np.array(ok)[:, None] & (labels != 3)


def prefix(hours, valid):
    """Weight one historical origin once per group and include it at equality."""
    times, inverse, counts = np.unique(hours[valid], return_inverse=True, return_counts=True)
    end = np.searchsorted(times, hours - 12, side="right")
    scale = np.exp2((times - hours.min()) / 672.)
    age = np.exp2((hours.min() - hours + 12) / 672.)

    def weighted(array):
        increments = np.zeros((len(times) + 1, array.shape[1]))
        np.add.at(increments, inverse + 1, array[valid] * (scale / counts)[inverse, None])
        return np.cumsum(increments, axis=0)[end] * age[:, None]

    return weighted


def integrate(weighted, actual, prior, static, p, weather):
    hard = np.eye(3)[p.argmax(axis=1)]
    mean = weighted(np.column_stack([np.ones(len(actual)), p, hard, actual - prior, actual - static]))
    n = mean[:, :1]
    denom = np.maximum(n, 1e-20)
    pooled = mean[:, 7:12] / (128 + n)
    cold = mean[:, 12:] / (128 + n)
    slopes = np.zeros((len(p), 4, 5))
    for j in range(3):
        event = (weather == j)[:, None]
        delta = p[:, j:j + 1] - mean[:, 1 + j:2 + j] / denom
        peak = hard[:, j:j + 1] - mean[:, 4 + j:5 + j] / denom
        count = weighted(event)
        for arm, score in [(0, actual - prior), (2, actual.clip(min=0) - prior), (3, actual - static)]:
            bump = (weighted(event * score) - count * weighted(score) / denom) / (count + 24.)
            slopes[:, arm] += delta * bump
            if arm == 0:
                slopes[:, 1] += peak * bump
    error = np.broadcast_to((actual - prior - pooled)[:, None, :], slopes.shape).copy()
    error[:, 3] = actual - static - cold
    cross = weighted((slopes * error).sum(-1))
    squares = weighted(np.square(slopes).sum(-1))
    coeff = np.clip(cross / (20 + squares), 0., 1.)
    return pooled, cold, slopes, coeff


def recompute(lib, old, ref, baseline, cells, p, labels, policy, drift, penalty, rated):
    sizes = old.GRID * rated
    step = np.diff(sizes, prepend=0.)
    direction, prob, cost = policy[:3]
    eligible = witness(lib, ref, labels)
    diagnostics = dict(eligible=eligible, alpha=np.empty(cells.shape))
    for key in ("common", "mixed", "utility"):
        diagnostics[key] = np.empty((*cells.shape, 5))
    pred = {arm: np.empty(cells.shape) for arm in ARMS}
    hours = (ref["issue"] - ref["issue"].min()) / lib.HOUR
    state = np.unravel_index(cells, (6, 4, 3, 3, 3, 5))[3]
    for delay in range(5):
        code = (state[:, delay] * 4 + (direction[cells[:, delay]] < 0) * 2 + [0, 0, 1, 1])
        for value in np.unique(code):
            rows, h = np.where(code == value)
            key = (rows, delay, h)
            idx = cells[key]
            sign = direction[idx]
            current = baseline[key]
            projected = sign * (ref["truth"][rows, h] - current)
            realized = 2 * np.clip(projected[:, None] / sizes, 0., 1.) - 1
            support = (prob[idx] + np.clip(drift[key], -.04, .04)).clip(0., 1.)
            for col in range(1, 5):
                support[:, col] = np.minimum(support[:, col], support[:, col - 1])
            base = 2 * np.cumsum(support * step, axis=1) / sizes - 1
            static = 2 * np.cumsum(prob[idx] * step, axis=1) / sizes - 1
            history = prefix(hours[rows], eligible[rows, h])
            pooled, cold, slopes, coeff = integrate(history, realized, base, static, p[key], labels[rows, h])
            diagnostics["alpha"][key] = coeff[:, 0]
            diagnostics["common"][key] = pooled
            diagnostics["mixed"][key] = slopes[:, 0]
            effects = slopes * coeff[..., None]
            for arm in ARMS:
                adjustment = pooled + effects[:, 0]
                prior = base
                if arm == "hard":
                    adjustment = pooled + effects[:, 1]
                elif arm == "no_cost":
                    adjustment = pooled + effects[:, 2]
                elif arm == "unit_weight":
                    adjustment = pooled + slopes[:, 0]
                elif arm == "pooled":
                    adjustment = pooled
                elif arm == "no_drift":
                    adjustment, prior = cold + effects[:, 3], static
                score = sizes * np.clip(prior + np.clip(adjustment, -.08, .08), -1, 1)
                if arm == "repeat":
                    score -= cost[idx] * penalty[key][:, None]
                if arm == "dynamic":
                    diagnostics["utility"][key] = score
                zero = np.full(len(idx), -np.inf if arm == "forced" else 0.)
                choice = np.column_stack([zero, score]).round(10).argmax(axis=1)
                pred[arm][key] = current + sign * np.r_[0., sizes][choice]
    return pred, diagnostics


def forecast_bins(pred, residual, weather, actual, p, utility, rated):
    """Post-decision diagnostics. Compare each issued action with the pooled action."""
    delta = pred["dynamic"] - pred["direct"]
    reference = pred["pooled"] - pred["direct"]
    levels = rated * np.array([0., .0025, .005, .01, .02, .04])
    index = np.argmin(abs(abs(reference[..., None]) - levels), axis=-1)
    scores = np.concatenate([np.zeros_like(residual[..., None]), utility], axis=-1)
    advance = scores.max(-1) - np.take_along_axis(scores, index[..., None], axis=-1)[..., 0]
    stronger = abs(delta) > abs(reference) + 1e-8
    weaker = abs(delta) < abs(reference) - 1e-8
    wrong = stronger & (delta * residual <= 0)
    stable = actual == 1
    known = actual < 3
    masks = dict(all=np.ones_like(stable), low=p[..., 1] < 1 / 3,
                 middle=(p[..., 1] >= 1 / 3) & (p[..., 1] < 2 / 3), high=p[..., 1] >= 2 / 3)
    for j, name in enumerate(["down", "stable", "up"]):
        masks["forecast_" + name] = p.argmax(axis=-1) == j
    report = {}
    for key, mask in masks.items():
        if not (mask & known).any():
            continue

        def contribution(subset):
            return weather[mask & subset].sum() / weather.size

        report[key] = dict(n=int(mask.sum()), forecast=p[..., 1][mask & known].mean(),
                           observed=stable[mask & known].mean(), expected=advance[mask].sum() / weather.size,
                           net=contribution(mask), stronger=contribution(stronger), weaker=contribution(weaker),
                           stable=contribution(stable), stable_add=contribution(stable & stronger),
                           stable_cut=contribution(stable & weaker), wrong=contribution(stable & wrong),
                           excess=contribution(stable & stronger & ~wrong & (weather < 0)),
                           right=contribution(stable & stronger & (weather > 0)))
    return report


def diagnostics(lib, ref, pred, p, labels, cells, sign, details, nine, ten, rated):
    truth = ref["truth"][:, None, :]
    residual = truth - pred["direct"]
    actual = np.broadcast_to(labels[:, None, :], residual.shape)
    issue = ref["issue"]
    active = abs(pred["dynamic"] - pred["direct"]) > 1e-8
    changed = abs(pred["pooled"] - pred["dynamic"]) > 1e-8
    loss = {k: abs(truth - a) for k, a in pred.items()}
    gain = loss["tenth"] - loss["dynamic"]
    weather = loss["pooled"] - loss["dynamic"]
    old_gain = loss["ninth"] - loss["tenth"]
    drift_interaction = old_gain - (abs(truth - nine["static"]) - abs(truth - ten["no_drift"]))
    rejected = loss["forced"] - loss["dynamic"]
    repeat = loss["repeat"] - loss["dynamic"]
    gap = abs(ten["free"] - ten["double"])
    heavy = (gap > 1e-8) & (ten["penalty"] >= 2 - 1e-10)
    support = .5 + .5 * (abs(truth - ten["double"]) - loss["free"]) / np.maximum(gap, 1e-8)
    estimate = ten["support"]
    alpha = details["alpha"]
    extra = np.mean(abs(alpha[..., None] * details["mixed"]), axis=-1)
    large = (abs(pred["dynamic"] - pred["direct"]) > .039 * rated)

    def decompose(mask):
        if not mask.any():
            return None
        def weighted(array, subset=mask):
            return np.average(array[subset], weights=gap[subset], axis=0)
        stats = dict(n=int(mask.sum()), p=weighted(p).tolist(), expected=weighted(estimate),
                     observed=weighted(support), positive=float((sign[mask] > 0).mean()))
        shares, by_weather = [], []
        for j in range(3):
            part = mask & (actual == j)
            shares.append(float(gap[part].sum() / gap[mask].sum()))
            by_weather.append(weighted(support, part) if part.any() else None)
        stats.update(shares=shares, support=by_weather)
        if None not in by_weather:
            stats["remixed"] = float(np.dot(stats["p"], by_weather))
            np.testing.assert_allclose(np.dot(shares, by_weather), stats["observed"], atol=1e-10)
        return stats

    def distribution(mask):
        if not mask.any():
            return dict(n=0)
        return dict(n=int(mask.sum()), quantiles=np.quantile(residual[mask], [.1, .5, .9]).tolist(),
                    sign_hit=float((residual[mask] * sign[mask] > 0).mean()))

    def breakdown(mask):
        record = distribution(mask)
        if not mask.any():
            return record
        record.update(active=active[mask].mean(), changed=changed[mask].mean(), alpha=alpha[mask].mean(),
                      alpha_zero=(alpha[mask] == 0).mean(), large=large[mask].mean(),
                      avg_adjustment=extra[mask].mean())
        for key, value in [("total", gain), ("vs_free", loss["free"] - loss["dynamic"]),
                           ("weather", weather), ("repeat", repeat), ("skip", rejected),
                           ("ten", old_gain), ("overlap", drift_interaction), ("vs_base", abs(residual) - loss["dynamic"])]:
            sample = value[mask]
            record[key] = dict(mean=sample.mean(), contribution=sample.sum() / value.size,
                               profit=sample.clip(min=0).sum() / value.size,
                               cost=(-sample).clip(min=0).sum() / value.size)
        return record

    groups = dict(all=breakdown(np.ones_like(active)), heavy=breakdown(heavy),
                  other=breakdown(~heavy), changed=breakdown(changed))
    state = (cells // 15) % 3
    for i, name in enumerate(["down", "stable", "up", "missing"]):
        groups[name] = breakdown(actual == i)
        groups["heavy_" + name] = breakdown(heavy & (actual == i))
        for side, tag in [(-1, "negative"), (1, "positive")]:
            mask = (actual == i) & (sign == side)
            groups[name + "_" + tag] = distribution(mask)
            groups["heavy_" + name + "_" + tag] = distribution(mask & heavy)
        groups[f"h{i + 1}"] = breakdown(np.broadcast_to(np.arange(4) == i, actual.shape))
        times = np.array_split(np.unique(issue), 4)[i]
        groups[f"q{i + 1}"] = breakdown(np.broadcast_to(np.isin(issue, times)[:, None, None], actual.shape))
        if i < 3:
            groups[f"state{i}"] = breakdown(state == i)
    stats = {}
    for side, tag in [(0, "all"), (1, "positive"), (-1, "negative")]:
        stats[tag] = decompose(heavy & (actual < 3) & ((side == 0) | (sign == side)))
    day = issue // (24 * lib.HOUR)
    interval = lib.intervals(day - day.min(), 7, drift_interaction.mean(axis=(1, 2)))
    bins = forecast_bins(pred, residual, weather, actual, p, details["utility"], rated)
    return dict(groups=groups, composition=stats, forecast=bins,
                overlap_ci=interval.tolist() if interval is not None else None,
                eligible=float(details["eligible"].mean()), eligible_cells=int(details["eligible"].sum()))


def inspect(lib, old, roots, farm, split, rated, ref, temperature, saved):
    with np.load(roots[7] / farm / "policy.npz") as seven, np.load(roots[8] / farm / "policy.npz") as eight:
        policy = old.reconstruct(seven, eight, rated)
    data = {}
    fields = {4: ["direct", "LUG"], 5: ["LUG", "labels"], 6: ["response"], 7: ["cells", "selective"],
              8: ["calibrated"], 9: ["drift", "static", "dynamic", "no_penalty"],
              10: ["dynamic", "penalty", "support", "free", "double", "no_drift"]}
    for version, names in fields.items():
        with np.load(roots[version] / farm / f"{split}.npz") as z:
            for key in ("turbines", "issue"):
                np.testing.assert_array_equal(z[key], ref[key])
            data[version] = {key: z[key] for key in names}
    nine, ten = data[9], data[10]
    p = np.power(data[5]["LUG"].astype(float), np.reciprocal(np.array(temperature, float))[:, None])
    p /= p.sum(axis=-1, keepdims=True)
    labels, cells = data[5]["labels"], data[7]["cells"].astype(int)
    pred = {key: value.astype(float) for v in [4, 6, 7, 8] for key, value in data[v].items() if key != "cells"}
    pred.update(ninth=nine["dynamic"], free=nine["no_penalty"], tenth=ten["dynamic"])
    sign = policy[0][cells]
    error = sign * (ref["truth"][:, None, :] - pred["direct"])
    actions, drift, _ = old.recompute(ref["issue"], error, cells, p[..., 2] - p[..., 0], policy, rated, lib.HOUR)
    drift_error = old.distance(drift, nine["drift"])
    old.distance(pred["free"], pred["direct"] + actions["no_penalty"])
    old.distance(pred["ninth"], pred["direct"] + actions["dynamic"])
    forecasts, details = recompute(lib, old, ref, pred["direct"], cells, p, labels, policy,
                                   drift, ten["penalty"], rated)
    with np.load(roots[11] / farm / f"{split}.npz") as z:
        for key in ("issue", "turbines"):
            np.testing.assert_array_equal(z[key], ref[key])
        np.testing.assert_array_equal(z["eligible"], details["eligible"])
        errors = {k: old.distance(details[k], z[k]) for k in ("alpha", "utility", "common", "mixed")}
        power_error = max(old.distance(z[k], v) for k, v in forecasts.items())
    pred.update(forecasts)
    score_error, passed = old.scores(lib, ref["issue"], ref["truth"], pred, saved)
    report = diagnostics(lib, ref, pred, p, labels, cells, sign, details, nine, ten, rated)
    return dict(drift_error=drift_error, power_error=power_error, score_error=score_error,
                errors=errors, positive=passed, **report)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--logs", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=list(PIN))
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve(strict=True)))
    from scripts import audit_paired_gain_v2 as lib
    from scripts import audit_paired_gain_v9 as old

    mode = args.mode
    roots = {v: args.logs / f"paired_gain_v{v}" / mode for v in range(4, 12)}
    results = json.loads((roots[11] / "results.json").read_bytes())
    lib.check(results["git"] == [RUN, False] and results["mode"] == mode, "run identity")
    receipt = lib.archive(roots[11])
    inputs = {"10": lib.archive(roots[10], PIN[mode])}
    upstream = json.loads((roots[10] / "results.json").read_bytes())
    for version in range(4, 10):
        inputs[str(version)] = lib.archive(roots[version], upstream["inputs"][str(version)]["sha256"])
    lib.check(inputs == results["inputs"] and upstream["protocol"] == results["protocol"], "input pins")
    info = json.loads((roots[5] / "results.json").read_bytes())
    checks = {}
    for farm, (_, rated) in lib.FARMS.items():
        checks[farm] = {}
        temp = info["farms"][farm]["temperatures"]["LUG"]
        for split in ("V1", "V2"):
            ref = lib.references(args.repo, args.logs / "X2/x2_91d4d20/a/A/keys", farm, split, mode == "smoke")
            saved = results["farms"][farm][split]
            checks[farm][split] = inspect(lib, old, roots, farm, split, rated, ref, temp, saved)
            print(farm, split, checks[farm][split]["power_error"], flush=True)

    decisions = {}
    if mode == "dev":
        joint = ["free", "tenth", "pooled", "forced", "ninth"]
        replace = joint + ["direct", "selective", "response", "calibrated", "LUG"]
        full = replace + ["hard", "unit_weight", "no_cost", "no_drift", "repeat"]
        tests = {name: [name] for name in full}
        tests.update(joint=joint, replace=replace, full=full)
        for name, required in tests.items():
            farms = [k for k, v in checks.items() if set(required).issubset(v["V2"]["positive"])]
            decisions[name] = dict(farms=farms, passed=len(farms) >= 2)
    lib.check(decisions == results["decisions"], "decision mismatch")
    report = dict(code=RUN, archive=receipt, inputs=inputs, farms=checks, decisions=decisions)
    path = roots[11].parent / f"{mode}_audit.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(path, lib.digest(path), receipt)


if __name__ == "__main__":
    main()
