"""Independent causal replay, scoring and attribution for the paired-gain v9 experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

RUN = "cac07b88bcf1811683bb809fcac032c3d81e4ef4"
PINS = {"smoke": "52076eac33b88cd72cbd984a049103324e0d79a287070859ef33358c05d30c18",
        "dev": "a532cb400047a625ce869c9bace36db03b73c7ec7175e805c77426624d948283"}
GRID = np.array([.0025, .005, .01, .02, .04])
JOINT = ["direct", "response", "selective", "calibrated", "static", "forced"]
OTHER = ["fast", "slow", "average", "no_weather", "no_state", "no_penalty", "late"]


def distance(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
    return float(np.max(np.abs(np.asarray(actual) - expected)))


def reconstruct(seven, eight, rated):
    right, wrong, excess, _ = np.moveaxis(seven["table_response"], -1, 0)
    benefit = right - wrong - excess
    bottom = benefit.min(axis=0)
    choice = bottom.round(10).argmax(axis=1)
    direction = 1 - 2 * (choice % 2)
    distance(seven["forced"], direction * GRID[choice // 2] * rated)
    sizes = GRID * rated
    columns = choice[:, None] % 2 + 2 * np.arange(5)
    ids = np.arange(len(choice))[:, None], columns
    prior7 = np.diff((right[0] - excess[0] / 2)[ids], axis=1, prepend=0) / np.diff(sizes, prepend=0)
    prior8 = (eight["side"][:, None, :] * eight["survival"]).reshape(len(choice), 10)[ids]
    return direction, (prior7 + prior8) / 2, (benefit[0] - bottom)[ids], prior7, prior8


def historical(hours, group, residual, lag):
    """Per-group prefix sums with analytic age weights, independent of the online recurrence."""
    order = np.argsort(group, kind="stable")
    cuts = np.flatnonzero(np.diff(group[order])) + 1
    updated = np.empty((2, len(hours), 5))
    for idx in np.split(order, cuts):
        when, inv, count = np.unique(hours[idx], return_inverse=True, return_counts=True)
        votes = np.zeros((len(when), 5))
        np.add.at(votes, inv, residual[idx])
        votes /= count[:, None]
        end = np.searchsorted(when + lag, when, side="right")
        for k, (decay, offset) in enumerate([(72, 32), (672, 128)]):
            weights = np.exp2((when - when[0]) / decay)
            total = np.vstack((np.zeros(5), np.cumsum(votes * weights[:, None], axis=0)))
            volume = np.r_[0., weights.cumsum()]
            denominator = volume[end] + offset * np.exp2((when - lag - when[0]) / decay)
            updated[k, idx] = (total[end] / denominator[:, None])[inv]
    return updated


def intersection(pair):
    return np.median(np.stack([*pair, np.zeros_like(pair[0])]), axis=0)


def recompute(issue, signed_error, cells, weather, policy, rated, hour):
    sign, q, risk, _, _ = policy
    dims = cells.shape
    flat = cells.ravel()
    direction = sign[flat]
    prior = q[flat]
    widths = np.diff(GRID * rated, prepend=0.)
    actual = np.diff(np.minimum(np.maximum(signed_error.ravel()[:, None], 0.), GRID * rated),
                     axis=1, prepend=0.) / widths
    innovation = actual - prior
    hours = np.repeat((issue - issue.min()) / hour, 20)
    zone = np.select([weather.ravel() <= -.25, weather.ravel() >= .25], [0, 2], default=1)
    state = np.unravel_index(flat, (6, 4, 3, 3, 3, 5))[3]
    horizon = np.tile([0, 0, 1, 1], len(issue) * 5)
    delay = np.tile(np.repeat(np.arange(5), 4), len(issue))
    base = 4 * delay + 2 * horizon + (direction > 0)
    group = base + 20 * zone + 60 * state
    fast, slow = historical(hours, group, innovation, 5)
    change = intersection((fast, slow))

    def select(adjustment, penalize=True, force=False):
        prob = np.clip(prior + np.maximum(-.04, np.minimum(.04, adjustment)), 0, 1)
        score = np.zeros((len(flat), 6))
        if force:
            score[:, 0] = -np.inf
        for col in range(5):
            prob[:, col] = prob[:, :col + 1].min(axis=1)
            score[:, col + 1] = (prob[:, :col + 1] @ (2 * widths[:col + 1])
                                   - GRID[col] * rated)
        if penalize:
            score[:, 1:] -= risk[flat]
        level = score.round(10).argmax(axis=1)
        return (direction * np.r_[0., GRID * rated][level]).reshape(dims)

    actions = dict(dynamic=select(change), static=select(0.), forced=select(change, force=True),
                   fast=select(fast), slow=select(slow), average=select((fast + slow) / 2),
                   no_penalty=select(change, penalize=False))
    for name, code, lag in [("no_weather", base + 20 * state, 5), ("no_state", base + 20 * zone, 5),
                            ("late", group, 173)]:
        actions[name] = select(intersection(historical(hours, code, innovation, lag)))
    return actions, change.reshape(*dims, 5), actual.reshape(*dims, 5)


def scores(lib, issue, truth, pred, original):
    day = issue // (24 * lib.HOUR)
    times, origin = np.unique(issue, return_inverse=True)
    lib.check(len(times) == original["origins"] and len(issue) == original["windows"], "counts")
    lib.check(set(pred) == set(original["mae"]), "forecast list")
    loss = {k: abs(truth[:, None, :] - v) for k, v in pred.items()}
    error = 0.
    passing = []
    for key, row in loss.items():
        error = max(error, distance(row.mean(), original["mae"][key]))
        if key == "dynamic":
            continue
        saved = original["gains"][key]
        delta = (row - loss["dynamic"]).reshape(len(issue), 20).mean(axis=1)
        error = max(error, distance(delta.mean(), saved["mean_kw"]))
        for label, index, width in [("days7", day - day.min(), 7), ("issues8", origin, 8)]:
            ci = lib.intervals(index, width, delta)
            if ci is None:
                lib.check(saved[label] is None, "missing CI")
            else:
                error = max(error, distance(ci, saved[label]))
                if label == "days7" and ci[0] > 0:
                    passing.append(key)
    return error, passing


def diagnose(lib, issue, pred, error, cells, weather, policy, drift, actual, rated):
    direction, prior, charge, q7, q8 = policy
    times, ids = np.unique(issue, return_inverse=True)
    previous = np.searchsorted(times, times - 5 * lib.HOUR, side="right") - 1
    valid = previous >= 0
    seven, eight, nine, static = [np.round(pred[k] - pred["direct"], 7)
                                  for k in ("selective", "calibrated", "dynamic", "static")]
    gains = np.stack([abs(error) - abs(error - a) for a in (seven, eight, nine, static)])
    orig, old, new, fixed = gains

    def corr(values):
        mean = np.bincount(ids, values.mean(axis=(1, 2))) / np.bincount(ids)
        x, y = mean[valid], mean[previous[valid]]
        if x.std() and y.std():
            return float(np.corrcoef(x, y)[0, 1])

    days = issue // (24 * lib.HOUR)

    def group(mask, interval=False):
        mask = np.broadcast_to(mask, cells.shape)
        if not mask.any():
            return dict(n=0)
        value = gains[:, mask].mean(axis=1)
        row = dict(n=int(mask.sum()), origins=int(len(np.unique(issue[mask.any(axis=(1, 2))]))),
                   gain_789static=value.tolist(),
                   size_789=[float(abs(a[mask]).mean()) for a in (seven, eight, nine)],
                   relative_8=float((new - old)[mask].mean()),
                   contribution_8=float(((new - old) * mask).mean()),
                   contribution_static=float(((new - fixed) * mask).mean()))
        if interval:
            delta = ((new - old) * mask).mean(axis=(1, 2))
            ci = lib.intervals(days - days.min(), 7, delta)
            row["contribution_ci"] = None if ci is None else ci.tolist()
        return row

    changed = abs(seven) > abs(eight)
    largest = abs(seven) == rated * .04
    groups = {"all": group(True), "max": group(largest, True), "shrink8": group(changed, True)}
    for key, action in [("vs8", eight), ("vs_static", static)]:
        for label, mask in [("start", (action == 0) & (nine != 0)),
                            ("increase", (abs(nine) > abs(action)) & (action != 0)),
                            ("decrease", (abs(nine) < abs(action)) & (nine != 0)),
                            ("stop", (nine == 0) & (action != 0))]:
            groups[f"{key}_{label}"] = group(mask, True)

    zone = np.select([weather >= .25, weather <= -.25], [1, -1], default=0)
    for name, val in [("up", 1), ("down", -1), ("neutral", 0)]:
        groups[name] = group(zone == val)
        groups["shrink8_" + name] = group(changed & (zone == val), True)
    # Direction transitions in the forecast trajectory at a single issue.
    for name, mask in [("persist", zone[..., 1:] == zone[..., :-1]),
                       ("reverse", zone[..., 1:] * zone[..., :-1] < 0),
                       ("onset", (zone[..., :-1] == 0) & (zone[..., 1:] != 0)),
                       ("fade", (zone[..., :-1] != 0) & (zone[..., 1:] == 0))]:
        groups[name] = group(np.pad(mask, ((0, 0), (0, 0), (1, 0))))
    for i in range(3):
        groups[f"state{i}"] = group((cells // 15) % 3 == i)
    for i, part in enumerate(np.array_split(times, 4)):
        time = np.isin(issue, part)[:, None, None]
        groups[f"quarter{i}"] = group(time)
        groups[f"max_q{i}"] = group(time & largest)
        groups[f"h{i + 1}"] = group(np.arange(4) == i)
    q = prior[cells]
    adjusted = np.minimum.accumulate(np.clip(q + np.clip(drift, -.04, .04), 0, 1), axis=-1)
    change = adjusted - q
    summary = {}
    for name, mask in [("all", np.ones(cells.shape, bool)), ("max", largest), ("shrunk", changed)]:
        if not mask.any():
            continue
        summary[name] = dict(q7=q7[cells[mask]].mean(axis=0).tolist(), q8=q8[cells[mask]].mean(axis=0).tolist(),
                             signed_positive=float((error[mask] * direction[cells[mask]] > 0).mean()),
                             prediction=adjusted[mask].mean(axis=0).tolist(),
                             actual=actual[mask].mean(axis=0).tolist(),
                             penalty=charge[cells[mask]].mean(axis=0).tolist())
    for label, mask in [("positive", change > 1e-10), ("negative", change < -1e-10),
                        ("flat", abs(change) <= 1e-10)]:
        if mask.any():
            summary[label] = dict(fraction=float(mask.mean()), forecast=float(change[mask].mean()),
                                  realized=float((actual - q)[mask].mean()))
    mse = ((actual - q) ** 2 - (actual - adjusted) ** 2).mean(axis=(1, 2, 3))
    ci = lib.intervals(days - days.min(), 7, mse)
    return dict(latest=dict(error=corr(error), weather=corr(weather), gain7_over_8=corr(orig - old)),
                groups=groups, support=summary, q_mse_gain=float(mse.mean()),
                q_mse_ci=None if ci is None else ci.tolist())


def breakdown(pred, labels, error, issue, rated):
    """Post hoc only. Matched actual wind categories never enter the online estimator."""
    wind = np.broadcast_to(labels[:, None, :], error.shape)
    base = pred["direct"]
    actions = {k: np.round(pred[k] - base, 7) for k in ("selective", "calibrated", "dynamic", "no_penalty")}
    seven, eight, nine, free = actions.values()
    gain = np.stack([abs(error) - abs(error - a) for a in actions.values()])
    bigger = abs(free) > abs(nine)
    masks = dict(uncharged_start=bigger & (nine == 0), uncharged_increase=bigger & (nine != 0),
                 uncharged_decrease=abs(free) < abs(nine))
    for name, selected in [("all", np.ones_like(seven, bool)), ("max", abs(seven) == .04 * rated),
                           ("shrink", abs(eight) < abs(seven)), ("bigger", bigger)]:
        for label, desc in enumerate(["down", "stable", "up", "missing"]):
            masks[f"{name}_{desc}"] = selected & (wind == label)
    result = {}
    for key, mask in masks.items():
        if mask.any():
            means = gain[:, mask].mean(axis=1)
            result[key] = dict(n=int(mask.sum()), origins=int(len(np.unique(issue[mask.any((1, 2))]))),
                               gain_789free=means.tolist(), size_789free=[float(abs(a[mask]).mean()) for a in actions.values()],
                               contribution_8_over_7=float(mask.mean() * (means[1] - means[0])),
                               contribution_9_over_8=float(mask.mean() * (means[2] - means[1])),
                               contribution_free_over_9=float(mask.mean() * (means[3] - means[2])))
    for i, name in enumerate(("all", "max", "shrink", "bigger")):
        expected = [error.size, int((abs(seven) == .04 * rated).sum()),
                    int((abs(eight) < abs(seven)).sum()), int(bigger.sum())][i]
        if sum(v["n"] for k, v in result.items() if k.startswith(name + "_")) != expected:
            raise ValueError("Incomplete wind classification")
    return result


def inspect(lib, roots, mode, farm, split, rated, ref, temperature, saved):
    path = Path(farm) / f"{split}.npz"
    def read(version, fields):
        with np.load(roots[version] / path) as src:
            for name in ("issue", "turbines"):
                np.testing.assert_array_equal(src[name], ref[name])
            return {name: src[name] for name in fields}

    with np.load(roots[7] / farm / "policy.npz") as seven, np.load(roots[8] / farm / "policy.npz") as eight:
        policy = reconstruct(seven, eight, rated)
    pred = read(4, ["direct", "LUG"])
    wind = read(5, ["LUG"])["LUG"].astype(float)
    p = wind ** np.reciprocal(np.asarray(temperature, dtype=float))[:, None]
    p /= p.sum(axis=-1, keepdims=True)
    weather = p[..., 2] - p[..., 0]
    pred.update(read(6, ["response"]))
    pred.update(read(7, ["selective", "cells"]))
    pred.update(read(8, ["calibrated"]))
    cells = pred.pop("cells")
    pred = {k: v.astype(float) for k, v in pred.items()}
    issue = ref["issue"]
    error = ref["truth"][:, None, :] - pred["direct"]
    for i in range(4):
        np.testing.assert_array_equal(ref["times"][:, i] + lib.HOUR, issue + (i + 2) * lib.HOUR)
    actions, drift, actual = recompute(issue, error * policy[0][cells], cells, weather, policy, rated, lib.HOUR)
    stored = read(9, [*actions, "drift"])
    delta = distance(drift, stored.pop("drift"))
    forecast = max(distance(pred["direct"] + value, stored[key]) for key, value in actions.items())
    pred.update(stored)
    score, passed = scores(lib, issue, ref["truth"], pred, saved)
    details = diagnose(lib, issue, pred, error, cells, weather, policy, drift, actual, rated)
    details["posthoc"] = breakdown(pred, read(5, ["labels"])["labels"], error, issue, rated)
    print(mode, farm, split, "max discrepancy", delta, forecast, score, flush=True)
    return dict(drift_error=delta, power_error=forecast, score_error=score, positive=passed, **details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--logs", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=list(PINS))
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve(strict=True)))
    from scripts import audit_paired_gain_v2 as lib

    mode = args.mode
    roots = {v: args.logs / f"paired_gain_v{v}" / mode for v in range(4, 10)}
    results = json.loads((roots[9] / "results.json").read_bytes())
    lib.check(results["git"] == [RUN, False] and results["mode"] == mode, "run identity")
    receipt = lib.archive(roots[9])
    inputs = {"8": lib.archive(roots[8], PINS[mode])}
    upstream = json.loads((roots[8] / "results.json").read_bytes())
    for i, name in enumerate(("fourth", "fifth", "sixth", "source"), 4):
        inputs[str(i)] = lib.archive(roots[i], upstream[name + "_sha256"])
    lib.check(inputs == results["inputs"] and upstream["protocol"] == results["protocol"], "input pins")
    info = json.loads((roots[5] / "results.json").read_bytes())
    checks = {}
    for farm, (_, rated) in lib.FARMS.items():
        checks[farm] = {}
        temp = info["farms"][farm]["temperatures"]["LUG"]
        for split in ("V1", "V2"):
            ref = lib.references(args.repo, args.logs / "X2/x2_91d4d20/a/A/keys", farm, split, mode == "smoke")
            saved = results["farms"][farm][split]
            checks[farm][split] = inspect(lib, roots, mode, farm, split, rated, ref, temp, saved)

    decisions = {}
    if mode == "dev":
        tests = {name: [name] for name in ["LUG", *JOINT, *OTHER]}
        tests.update(joint=JOINT, replace=JOINT + ["LUG"], full=JOINT + OTHER + ["LUG"])
        for name, required in tests.items():
            farms = [k for k, v in checks.items() if set(required).issubset(v["V2"]["positive"])]
            decisions[name] = dict(farms=farms, passed=len(farms) >= 2)
    lib.check(decisions == results["decisions"], "decision mismatch")
    report = dict(code=RUN, archive=receipt, inputs=inputs, farms=checks, decisions=decisions)
    path = roots[9].parent / f"{mode}_audit.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(path, lib.digest(path), receipt)


if __name__ == "__main__":
    main()
