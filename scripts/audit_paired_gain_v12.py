"""Prefix replay of both MAE tails, conditional regressions and the locked V1 selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

RUN = "52940eead8ff10dba8fba2ba422b1a69dd279301"
PIN = {"smoke": "5a9752f0e87c36c82b81dce16906edfb3e08ee679af770a8aa2c0b30512decc9",
       "dev": "51d9456abf992134b44687b22ef482df551727e771f8d87e7be8d62c253efd7a"}
NAMES = ["v11", "v12", "v13", "v14", "v15", "v16"]


def prefix(times, votes, half):
    end = np.searchsorted(times, times - 5, side="right")
    scale = np.exp2(times / half).reshape((-1,) + (1,) * (votes.ndim - 1))
    sums = np.concatenate([np.zeros_like(votes[:1]), np.cumsum(votes * scale, axis=0)])
    return sums[end] * (2 ** (5 / half) / scale)


def check_tail(lib, old, previous, ref, power, cells, p, label, fitted, rated):
    direction = fitted[0][cells]
    error = (ref["truth"][:, None, :] - power) * direction
    _, drift, _ = old.recompute(ref["issue"], error, cells, p[..., 2] - p[..., 0], fitted, rated, lib.HOUR)
    _, details = previous.recompute(lib, old, ref, power, cells, p, label, fitted, drift,
                                    np.zeros_like(power), rated)
    return details["utility"].round(10)


def reverse_policy(old, seven, eight, rated):
    sign = -np.sign(seven["forced"])
    columns = (sign < 0)[:, None] + 2 * np.arange(5)
    lookup = np.arange(len(sign))[:, None], columns
    gross, wrong, excess, _ = seven["table_response"].transpose(3, 0, 1, 2)
    covered = (gross[0] - excess[0] * .5)[lookup]
    support = np.diff(covered, axis=1, prepend=0) / np.diff(rated * old.GRID, prepend=0)
    calibrated = (eight["side"][:, None, :] * eight["survival"]).reshape(len(sign), 10)[lookup]
    score = gross - wrong - excess
    return sign, (support + calibrated) / 2, (score[0] - score.min(axis=0))[lookup], support, calibrated


def design(ref, base, lug, code, probs, rates, rated):
    load = base / rated
    start = ref["anchor"].astype(float)[:, None] / rated
    motion = np.tanh((load - start) * 5)
    state = np.unravel_index(code, (6, 4, 3, 3, 3, 5))[3]
    hour = np.tile(np.array([-1., -1 / 3, 1 / 3, 1.]), (len(base), 1))
    wind = {k: z[:, :, -1] - z[:, :, 0] for k, z in probs.items()}
    net, stable = wind["LUG"], probs["LUG"][:, :, 1]
    trajectory = np.column_stack([start, load])
    terms = [np.ones(load.shape), load * 2 - 1, motion, np.tanh(40 * (base - lug) / rated),
             hour, state == 1, state == 2, *np.moveaxis(rates[..., [0, 1, 8, 9]], 2, 0),
             net, stable * 2 - 1, motion * net, motion * stable, net * hour,
             *[np.tanh((net - wind[k]) * 4) for k in ("L", "LG", "LU")],
             *[np.exp(-factor * abs(load - knot)) for factor in (50, 8) for knot in (0, 1)],
             np.tanh((load - load.mean(axis=1)[:, None]) * 15),
             np.tanh(12 * (trajectory[:, 1:] - trajectory[:, :-1]))]
    unit = np.eye(21)[ref["turbines"].astype(int)]
    return np.concatenate([np.stack(terms, axis=2), np.repeat(unit[:, None, :], 4, axis=1)], axis=2)


def independent(lib, ref, base, lug, cells, probs, sign, primary, reverse, rated):
    steps = np.array([1, -1, 2, -2, 4, -4, 8, -8, 16, -16]) / 400 * rated
    stamps, origin, count = np.unique(ref["issue"], return_inverse=True, return_counts=True)
    order = np.argsort(origin, kind="stable")
    cuts = np.r_[0, count.cumsum()[:-1]]
    hours = (stamps - stamps[0]) / lib.HOUR
    result = {key: np.empty_like(base) for name in NAMES for key in (name, name + "_force")}
    for d in range(5):
        current = base[:, d]
        error = ref["truth"] - current
        allowed = sign[:, d, :, None] == np.sign(steps)
        score = np.where(allowed, np.repeat(primary[:, d], 2, axis=2), np.repeat(reverse[:, d], 2, axis=2))
        rates = score / abs(steps)
        realized = 2 * np.clip(error[..., None] / steps, 0, 1) - 1
        x = design(ref, current, lug[:, d], cells[:, d], {k: p[:, d] for k, p in probs.items()}, rates, rated)
        all_values = np.concatenate([x, realized - rates], axis=2)
        votes = np.einsum("ijk,ijl->ikl", x, all_values)
        reduced = np.add.reduceat(votes[order], cuts, axis=0) / (4 * count[:, None, None])
        stats = prefix(hours, reduced, 672)
        experts = [np.where(allowed, score, score.clip(max=0)), score]
        for width in [11, 19, 46]:
            weights = np.linalg.solve(stats[:, :width, :width] + 16 * np.eye(width), stats[:, :width, -10:])
            change = np.einsum("ijk,ikl->ijl", x[..., :width], weights[origin])
            experts.append(np.clip(rates + change.clip(-.16, .16), -1, 1) * abs(steps))
        losses = []
        for i, name in enumerate(NAMES):
            if i == 0:
                utility = np.where(allowed, score, -np.inf)
            elif i < 5:
                utility = experts[i]
            else:
                relative = np.stack([losses[0] - loss for loss in losses], axis=-1)
                bands = (relative[:, ::2] + relative[:, 1::2]) / 2
                group = np.add.reduceat(bands[order], cuts, axis=0) / count[:, None, None]
                logits = prefix(hours, group, 336) / (.06 * rated)
                weights = np.exp(logits - logits.max(axis=2, keepdims=True))
                weights /= weights.sum(axis=2, keepdims=True)
                utility = np.einsum("nhk,knha->nha", np.repeat(weights[origin], 2, axis=1), np.array(experts))
            forced = steps[np.argmax(utility.round(10), axis=-1)]
            zero = np.zeros((*current.shape, 1))
            chosen = np.r_[0., steps][np.concatenate([zero, utility], axis=-1).round(10).argmax(axis=-1)]
            result[name][:, d] = current + chosen
            result[name + "_force"][:, d] = current + forced
            losses.append(abs(error - chosen))
    return result


def validate_scores(lib, old, ref, pred, saved, selected):
    truth = ref["truth"][:, None, :]
    issue = ref["issue"]
    stamps, index = np.unique(issue, return_inverse=True)
    days = issue // (24 * lib.HOUR)
    lib.check(saved["windows"] == len(issue) and saved["origins"] == len(stamps), "counts")
    loss = {k: abs(truth - v) for k, v in pred.items()}
    lib.check(set(loss) == set(saved["mae"]), "forecast keys")
    mae = {k: float(v.mean()) for k, v in loss.items()}
    err = max(old.distance(v, saved["mae"][k]) for k, v in mae.items())
    required = {f"{a}_vs_{b}" for a, prev in zip(NAMES[1:], NAMES) for b in ["v11", prev, a + "_force"]}
    required.update(f"{selected}_vs_{b}" for b in ["v11", "v10", "v9", "LUG", "direct", selected + "_force"])
    lib.check(required == set(saved["gains"]), "paired tests")
    positive = []
    for key, record in saved["gains"].items():
        a, b = key.split("_vs_")
        delta = (loss[b] - loss[a]).reshape(len(issue), 20).mean(axis=1)
        err = max(err, old.distance(delta.mean(), record["mean_kw"]))
        lower = []
        for label, cluster, width in [("issues8", index, 8), ("days7", days - days.min(), 7)]:
            bounds = lib.intervals(cluster, width, delta)
            if bounds is None:
                lib.check(record[label] is None, "CI absent")
            else:
                err = max(err, old.distance(bounds, record[label]))
                lower.append(bounds[0])
        if len(lower) == 2 and min(lower) > 0:
            positive.append(key)
    return mae, err, positive


def diagnostics(ref, pred, labels, sign, rated):
    y = ref["truth"][:, None, :]
    base = pred["direct"]
    error = y - base
    actual = np.broadcast_to(labels[:, None, :], error.shape)
    result = {}
    for name in NAMES[1:]:
        delta = abs(y - pred["v11"]) - abs(y - pred[name])
        proposal = pred[name] - base
        reverse = sign * proposal < -1e-8
        skip = abs(proposal) < 1e-8
        masks = {"reverse": reverse, "skip": skip, "same": ~(reverse | skip),
                 "low": base < .1 * rated, "high": base >= .9 * rated,
                 "middle": (base >= .1 * rated) & (base < .9 * rated)}
        for j, weather in enumerate(["down", "stable", "up", "missing"]):
            masks[weather] = actual == j
        groups = {key: dict(share=float(mask.mean()), contribution=float((delta * mask).mean()))
                  for key, mask in masks.items()}
        quarters = np.array_split(np.unique(ref["issue"]), 4)
        result[name] = dict(groups=groups, horizons=delta.mean((0, 1)).tolist(),
                            delays=delta.mean((0, 2)).tolist(), quarters=[
                                float(delta[np.isin(ref["issue"], q)].mean()) for q in quarters],
                            profit=float(delta.clip(min=0).mean()), cost=float((-delta).clip(min=0).mean()))
    return result


def inspect(lib, old, previous, repo, logs, roots, farm, split, rated, temperature, saved, selected, smoke):
    folder = logs / "X2/x2_91d4d20/a/A/keys"
    registry = json.loads((repo / "output/x2/x2_0f24875/a/A/registry.json").read_bytes())
    filename = f"{farm}_{split}.npz"
    lib.check(lib.digest(folder / filename) == registry["A/keys/" + filename], "X2 anchor")
    ref = lib.references(repo, folder, farm, split, smoke)
    fields = {4: ["direct", "LUG"], 5: ["L", "LU", "LG", "LUG", "labels"], 6: ["response"],
              7: ["cells", "selective"], 8: ["calibrated"], 9: ["dynamic"], 10: ["dynamic"],
              11: ["dynamic", "utility", "forced"]}
    data = {}
    for v, names in fields.items():
        with np.load(roots[v] / farm / f"{split}.npz") as z:
            for key in ("issue", "turbines"):
                np.testing.assert_array_equal(z[key], ref[key])
            data[v] = {k: z[k] for k in names}
    probs = {}
    for name in ["L", "LU", "LG", "LUG"]:
        values = data[5][name].astype(float) ** np.reciprocal(np.asarray(temperature[name], float))[:, None]
        probs[name] = values / values.sum(axis=-1, keepdims=True)
    pred = {k: x.astype(float) for v in (4, 6, 7, 8) for k, x in data[v].items() if k != "cells"}
    pred.update(v9=data[9]["dynamic"], v10=data[10]["dynamic"])
    with np.load(roots[7] / farm / "policy.npz") as seven, np.load(roots[8] / farm / "policy.npz") as eight:
        policy = old.reconstruct(seven, eight, rated)
        opposite = reverse_policy(old, seven, eight, rated)
    cells = data[7]["cells"].astype(int)
    sign = policy[0][cells]
    labels = data[5]["labels"]
    args = lib, old, previous, ref, pred["direct"], cells, probs["LUG"], labels
    main = check_tail(*args, policy, rated)
    reverse = check_tail(*args, opposite, rated)
    main_error = old.distance(main, data[11]["utility"])
    forecasts = independent(lib, ref, pred["direct"], pred["LUG"], cells, probs, sign, main, reverse, rated)
    np.testing.assert_array_equal(forecasts["v11"], data[11]["dynamic"])
    np.testing.assert_array_equal(forecasts["v11_force"], data[11]["forced"])
    with np.load(roots[12] / farm / f"{split}.npz") as z:
        for key in ("issue", "turbines"):
            np.testing.assert_array_equal(z[key], ref[key])
        reverse_error = old.distance(reverse, z["reverse"])
        power_error = max(old.distance(z[k], value) for k, value in forecasts.items())
    pred.update(forecasts)
    mae, score_error, positive = validate_scores(lib, old, ref, pred, saved, selected)
    stats = diagnostics(ref, pred, labels, sign, rated)
    edges = {"HoT": "2023-10-01", "Kelmarsh": "2021-07-01", "Penmanshiel": "2020-07-01"}
    boundary = int(np.datetime64(edges[farm], "ns").astype(np.int64))
    eligible = {}
    if split == "V1":
        mask = ref["times"].max(axis=1) <= boundary - lib.HOUR
        losses = {k: abs(pred[k] - ref["truth"][:, None, :])[mask] for k in NAMES}
        eligible = dict(cutoff=boundary, windows=int(mask.sum()),
                        mae={k: float(x.mean()) for k, x in losses.items()})
    else:
        lib.check(ref["issue"].min() >= boundary, "V2 cutoff")
    return dict(mae=mae, eligible=eligible, power_error=power_error, score_error=score_error, positive=positive,
                main_error=main_error, reverse_error=reverse_error, diagnostics=stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=list(PIN), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from scripts import audit_paired_gain_v2 as lib
    from scripts import audit_paired_gain_v9 as old
    from scripts import audit_paired_gain_v11 as previous

    mode = args.mode
    roots = {i: args.logs / f"paired_gain_v{i}" / mode for i in range(4, 13)}
    roots[12] = args.logs / "paired_gain_v12_r1" / mode
    receipt = lib.archive(roots[12])
    inputs = {"11": lib.archive(roots[11], PIN[mode])}
    ancestor = json.loads((roots[11] / "results.json").read_bytes())
    for i in range(4, 11):
        inputs[str(i)] = lib.archive(roots[i], ancestor["inputs"][str(i)]["sha256"])
    saved = json.loads((roots[12] / "results.json").read_bytes())
    lib.check(saved["git"] == [RUN, False] and saved["mode"] == mode, "run")
    lib.check(saved["inputs"] == inputs and saved["protocol"] == ancestor["protocol"], "input chain")
    choice = json.loads((roots[12] / "selection.json").read_bytes())
    lib.check(choice == saved["selection"], "selection")
    info = json.loads((roots[5] / "results.json").read_bytes())
    records = {farm: {} for farm in lib.FARMS}
    selected = "v11"
    for split in ("V1", "V2"):
        for farm, (_, rated) in lib.FARMS.items():
            temp = info["farms"][farm]["temperatures"]
            out = inspect(lib, old, previous, args.repo, args.logs, roots, farm, split, rated, temp,
                          saved["farms"][farm][split], selected, mode == "smoke")
            records[farm][split] = out
            print(farm, split, out["power_error"], out["score_error"], flush=True)
        if split == "V1":
            for name, step in zip(NAMES[1:], choice["steps"]):
                lib.check(step["model"] == name and step["previous"] == selected, "selection order")
                diff = []
                for farm in records:
                    eligible = records[farm]["V1"]["eligible"]
                    lib.check(eligible == choice["eligible"][farm], "V1 mature subset")
                    mae = eligible["mae"]
                    diff.append(mae[selected] - mae[name])
                    old.distance(diff[-1], step["gains"][farm])
                old.distance(sum(diff) / 3, step["average"])
                take = sorted(diff)[1] > 0 and min(diff) >= -.15 and sum(diff) >= .3
                lib.check(take == step["passed"], "acceptance")
                if take:
                    selected = name
            lib.check(selected == choice["selected"] and len(choice["steps"]) == 5, "selected")
            lib.check(choice["plateau"] == all(not s["passed"] for s in choice["steps"][-2:]), "plateau")
    if mode == "dev":
        primary, replace, changes = [], [], []
        for farm, by_split in records.items():
            v = by_split["V2"]
            changes.append(v["mae"]["v11"] - v["mae"][selected])
            passes = {k.split("_vs_")[1] for k in v["positive"] if k.startswith(selected + "_vs_")}
            if "v11" in passes:
                primary.append(farm)
            if {"v11", "LUG", "direct", "v9", "v10", selected + "_force"} <= passes:
                replace.append(farm)
        passed = sum(changes) >= .3 and min(changes) > 0 and len(primary) >= 2
        decision = dict(primary=primary, replace=replace, advance=passed, promote=passed and len(replace) >= 2)
        old.distance(sum(changes) / 3, saved["decisions"]["mean"])
        lib.check(all(saved["decisions"][k] == v for k, v in decision.items()), "decision")
    else:
        lib.check(saved["decisions"] == {}, "smoke")
    report = dict(code=RUN, archive=receipt, inputs=inputs, farms=records, selection=choice,
                  decisions=saved["decisions"])
    path = roots[12].parent / f"{mode}_audit.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(mode, lib.digest(path), receipt)


if __name__ == "__main__":
    main()
