"""Independent forward reconstruction, paired rescoring and fixed-action diagnostics."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = ("LUG", "direct", "joint", "split", "balanced", "response", "tree", "selective")
CONTROLS = ("forced", "half", "cap", "no_direction", "no_tail", "average")
HOUR = 3600000000000
CELLS = np.arange(3240)


def refit_codes(rows, sample, power, raw, temp, curve, rated, fit):
    last, previous = [rows[sample["idx"][:, j]].astype(float) for j in (-1, -2)]
    speed, pitch, rpm, kw = last[:, [0, 4, 5, 20]].T
    low, mid, high = np.interp([speed - 2, speed, speed + 2], curve["wind"], curve["power"])
    state = 2 * (mid - kw >= rated / 5).astype(int)
    state[(rpm < curve["rpm"] / 4) | (pitch >= 30)] = 1
    sector = np.searchsorted([.1, .9], mid / rated, side="right")
    prob = raw.astype(float) ** (1 / np.asarray(temp)[:, None])
    prob /= prob.sum(axis=-1, keepdims=True)
    weather = prob.argmax(-1)
    weather[prob[..., 0] >= .7] = 3
    weather[prob[..., 2] >= .7] = 4
    local = np.stack([speed, kw, speed ** 2, kw ** 2, speed - previous[:, 0], kw - previous[:, 20],
                      last[:, 7] - speed, last[:, 6] - kw, pitch, rpm, state == 1, state == 2], 1)
    delta = power["direct"] - kw[:, None, None]
    move = np.searchsorted([-.03, .03], delta / rated, side="right")
    ids = np.empty_like(move)
    use = fit.repeat(5)
    for h in range(4):
        base = power["direct"][:, :, h]
        z = delta[:, :, h]
        extra = np.stack([base, base ** 2, z, abs(z), z.clip(min=0)**2, z.clip(max=0)**2,
                          power["LUG"][:, :, h] - base], axis=2)
        x = np.hstack((local.repeat(5, axis=0), extra.reshape(-1, 7)))
        std = x[use].std(axis=0)
        u = (x - x[use].mean(axis=0)) / np.where(std < 1e-8, 1, std)
        target = prob[:, :, h, ::2].reshape(-1, 2)
        centered = target - target[use].mean(axis=0)
        gram = u[use].T @ u[use] / use.sum() + .002 * np.eye(u.shape[1])
        coef = np.linalg.solve(gram, u[use].T @ centered[use] / use.sum())
        gap = (centered - u @ coef).reshape(-1, 5, 2)
        signal = (gap[:, :, 1] * np.maximum(high - mid, rated / 40)[:, None] -
                  gap[:, :, 0] * np.maximum(mid - low, rated / 40)[:, None])
        level = np.searchsorted([.015, .06], abs(signal) / rated, side="right") + (signal >= 0) * 3
        ids[..., h] = (540 * level + 135 * h + (45 * sector + 15 * state)[:, None] +
                       5 * move[..., h] + weather[..., h])
    return ids


def rebuild(issue, cells, residual, rated):
    """Pool sufficient statistics by summing fine groups, independently of the training code."""
    actions = rated * np.array([1, -1, 2, -2, 4, -4, 8, -8, 16, -16]) / 400
    e = residual.ravel()
    times = np.repeat(np.unique(issue, return_inverse=True)[1], 20)
    idx = cells.ravel()
    sums = np.empty((3240, 10, 4))
    for j, a in enumerate(actions):
        profit = abs(e) - abs(e - a)
        pos = abs(a) * (np.sign(e) == np.sign(a))
        neg = abs(a) - pos
        for m, data in enumerate((pos, neg, pos - neg - profit, profit.clip(min=0))):
            sums[:, j, m] = np.bincount(idx, data, minlength=3240)
    excess = actions ** 2 / rated
    half = abs(actions) / 2
    prior = np.stack([half, half, excess, half - .75 * excess], axis=1)

    def pool(route, parent):
        size = route.max() + 1
        keys, counts = np.unique(route[idx] + times * size, return_counts=True)
        square = np.bincount(keys % size, counts.astype(float)**2, minlength=size)
        volume = np.bincount(route[idx], minlength=size)
        support = (volume ** 2 / np.maximum(square, 1))[route, None, None]
        total = np.stack([np.bincount(route, col, minlength=size) for col in sums.reshape(3240, 40).T], 1)
        mean = total.reshape(size, 10, 4)[route] / np.maximum(1, volume[route, None, None])
        return (support * mean + 128 * parent) / (support + 128)

    broad = pool(CELLS // 135, pool(CELLS // 540, prior))
    pooled = (pool(CELLS // 15, broad) + pool(CELLS // 135 * 15 + CELLS % 15, broad)) / 2
    return pool(CELLS, pooled)


def group_ids(table):
    return 4 * (CELLS // 135 % 4) + 2 * (CELLS // 15 % 3 > 0) + (table[:, 1, 0] > table[:, 0, 0])


def check_folds(feed, sample, power, raw, temp, meta, rated, policy):
    issue = sample["issue"]
    error = sample["truth"][:, None, :] - power["direct"]
    max_error = 0.
    details = []
    for i, stamps in enumerate(np.array_split(np.unique(issue), 5)[1:]):
        fit = issue <= stamps.min() - 5 * HOUR
        hold = (issue >= stamps.min()) & (issue <= stamps.max())
        np.testing.assert_array_equal([issue[fit].max() + 5 * HOUR, stamps.min(), stamps.max()],
                                      policy["limits"][i])
        codes = refit_codes(feed, sample, power, raw, temp, meta["curve"], rated, fit)
        rebuilt = rebuild(issue[fit], codes[fit], error[fit], rated)
        recorded = policy[f"fold{i}"]
        np.testing.assert_allclose(rebuilt, recorded, atol=1e-8, rtol=0)
        max_error = max(max_error, float(abs(rebuilt - recorded).max()))
        idx = codes[hold].ravel()
        clock = issue[hold].repeat(20)
        membership = group_ids(recorded)[idx]
        margin = abs(recorded[:, 0, 0] - recorded[:, 1, 0]) / (rated / 400)
        cal = []
        for g in range(16):
            mask = membership == g
            unique, inv, count = np.unique(clock[mask], return_counts=True, return_inverse=True)
            weight = 1. / count[inv]
            selected = idx[mask]
            a = margin[selected]
            signed = (1 - 2 * (g % 2)) * error[hold].ravel()[mask]
            b = (1.28 + np.sum(weight * a * np.sign(signed))) / (1.28 + np.sum(weight * a * a))
            gross, _, excess, _ = recorded[selected, 8 + g % 2].T
            ratio = .5 * excess / gross
            same = weight * (signed > 0)
            scale = (12.8 + np.sum(same * np.maximum(0, 1 - signed / (.04 * rated)))) / (
                12.8 + np.sum(same * ratio))
            cal.append([float(np.clip(b, 0, 1)), float(np.clip(scale, .5, 2)), len(unique)])
        np.testing.assert_allclose(cal, policy["calibration"][i], rtol=0, atol=1e-8)
        details.append(dict(fit=len(np.unique(issue[fit])), hold=len(stamps), calibration=cal))
    return dict(max_table_error=max_error, folds=details)


def check_policy(policy, previous, rated):
    grid = rated * np.array([1, 2, 4, 8, 16]) / 400
    actions = (grid[:, None] * [1, -1]).ravel()
    table = previous["table_response"]
    groups = group_ids(table[0])
    calibration = policy["calibration"][:, groups]
    slope = np.percentile(calibration[..., 0], 25, axis=0)
    scale = np.percentile(calibration[..., 1], 75, axis=0)
    mean = calibration.mean(axis=0)
    ones = np.ones_like(slope)
    settings = dict(calibrated=(slope, scale), average=(mean[:, 0], mean[:, 1]),
                    no_direction=(ones, scale), no_tail=(slope, ones), selective=(ones, ones))
    mass = table[:, :, :2, 0] / grid[0]
    for name, (b, k) in settings.items():
        value = np.empty(table.shape[:-1])
        for sign in (0, 1):
            p = .5 * ((1 + b) * mass[..., sign] + (1 - b) * mass[..., 1 - sign])
            if name == "calibrated":
                np.testing.assert_allclose(p[0], policy["side"][:, sign], atol=1e-10)
            total, last = 0., 0.
            for j, upper in enumerate(grid):
                step = upper - (grid[j-1] if j else 0.)
                col = 2 * j + sign
                shortfall = table[..., col, 2] / (2 * mass[..., sign])
                loss = np.minimum(step, (shortfall - last) * k)
                if name == "calibrated":
                    np.testing.assert_allclose(1 - loss[0] / step, policy["survival"][:, j, sign], atol=1e-9)
                total += loss
                value[..., col] = upper * (2 * p - 1) - 2 * p * total
                last = shortfall
        best_by_action = np.round(np.min(value, axis=0), 10)
        pick = np.argsort(-best_by_action, axis=1, kind="stable")[:, 0]
        best = best_by_action[CELLS, pick]
        forecast = actions[pick].copy()
        forecast[best <= 0] = 0.
        if name == "calibrated":
            np.testing.assert_allclose(value[0], policy["value"], atol=1e-9)
            np.testing.assert_allclose(best, policy["score"], atol=1e-9)
            np.testing.assert_array_equal(actions[pick], policy["forced"])
        actual = previous["selective"] if name == "selective" else policy[name]
        np.testing.assert_array_equal(actual, forecast)
    np.testing.assert_array_equal(policy["half"], previous["selective"] / 2)
    np.testing.assert_array_equal(policy["cap"], np.sign(previous["selective"]) *
                                  np.minimum(abs(previous["selective"]), rated / 100))


def analysis(ref, power, previous, policy, cells, rated, lib):
    issue = ref["issue"]
    day = issue // (24 * HOUR)
    day -= day.min()
    e = ref["truth"][:, None, :] - power["direct"]
    proposal = previous["forced"][cells]
    a = previous["selective"][cells]
    b = policy["calibrated"][cells]
    outcome = (proposal * e > 0).astype(float)
    amount = abs(proposal)
    benefit = abs(e) - abs(e - proposal)
    overshoot = (2 * outcome - 1) * amount - benefit
    first = previous["stats"][cells]
    column = np.rint(np.log2(amount * 400 / rated)).astype(int) * 2 + (proposal < 0)
    p7 = first[..., 0] / amount
    p8 = policy["side"][cells, (proposal < 0).astype(int)]
    gain7 = first[..., 0] - first[..., 1] - first[..., 2]
    gain8 = policy["value"][cells, column]
    excess8 = amount * (2 * p8 - 1) - gain8
    improve7 = abs(e) - abs(e - a)
    improve8 = abs(e) - abs(e - b)
    diff = improve8 - improve7
    brier7 = (p7 - outcome) ** 2
    brier8 = (p8 - outcome) ** 2
    loss7 = abs(first[..., 2] - overshoot)
    loss8 = abs(excess8 - overshoot)

    def interval(grid):
        windows = grid.mean((1, 2))
        bounds = lib.intervals(day, 7, windows)
        return dict(mean_kw=float(windows.mean()), days7=None if bounds is None else bounds.tolist())

    def summarize(mask):
        if not mask.any():
            return None

        def avg(x):
            return float(x[mask].mean())

        return dict(n=int(mask.sum()), origins=len(np.unique(issue[mask.any((1, 2))])),
                    forecast7=avg(p7), forecast8=avg(p8), hit=avg(outcome),
                    brier7=avg(brier7), brier8=avg(brier8),
                    excess7=avg(first[..., 2]), excess8=avg(excess8), excess=avg(overshoot),
                    mae_excess7=avg(loss7), mae_excess8=avg(loss8),
                    expected7=avg(gain7), expected8=avg(gain8), realized=avg(benefit),
                    direction_bias7=avg(2 * amount * (p7 - outcome)),
                    direction_bias8=avg(2 * amount * (p8 - outcome)),
                    applied7=avg(a != 0), applied8=avg(b != 0), amount7=avg(abs(a)), amount8=avg(abs(b)),
                    gain7=avg(improve7), gain8=avg(improve8), contribution=interval(diff * mask))

    def profile(mask):
        """Follow the original proposal direction at each successive action interval."""
        if not mask.any():
            return None
        index = cells[mask]
        sign = (proposal[mask] < 0).astype(int)
        correct = outcome[mask]
        signed = np.sign(proposal[mask]) * e[mask]
        steps = []
        last = 0.
        covered = np.zeros(len(index))
        for j, upper in enumerate(rated * np.array([1, 2, 4, 8, 16]) / 400):
            width = upper - last
            observed = np.clip((signed - last) / width, 0., 1.)
            stats = previous["table_response"][0, index, 2 * j + sign]
            next_covered = stats[:, 0] - stats[:, 2] / 2
            raw = (next_covered - covered) / width
            calibrated = p8[mask] * policy["survival"][index, j, sign]
            steps.append(dict(upper=float(upper), observed=float(observed.mean()),
                              raw=float(raw.mean()), calibrated=float(calibrated.mean()),
                              marginal_kw=float((2 * observed.mean() - 1) * width)))
            covered, last = next_covered, upper
        return dict(steps=steps, beyond=float((signed >= amount[mask]).mean()),
                    overshoot=float(((signed < amount[mask]) & (correct > 0)).mean()),
                    harmful_overshoot=float(((benefit[mask] < 0) & (correct > 0)).mean()))

    masks = dict(all=np.ones_like(a, bool), decline=a == 0, large=amount >= .02 * rated,
                 max=amount == .04 * rated, retained=(a == b) & (a != 0), idle=(a == 0) & (b == 0),
                 start=(a == 0) & (b != 0), stop=(a != 0) & (b == 0), flip=a * b < 0,
                 grow=(a * b > 0) & (abs(b) > abs(a)), shrink=(a * b > 0) & (abs(b) < abs(a)))
    for i in range(3):
        masks[f"state{i}"] = cells // 15 % 3 == i
    for i in range(4):
        masks[f"hour{i+1}"] = cells // 135 % 4 == i
    groups = {k: summarize(m) for k, m in masks.items()}
    blocks = []
    for times in np.array_split(np.unique(issue), 4):
        active = np.isin(issue, times)[:, None, None]
        blocks.append({k: summarize(active & masks[k]) for k in ("all", "decline", "large", "max")})
    profiles = {k: profile(masks[k]) for k in ("decline", "large", "max")}
    return dict(groups=groups, blocks=blocks, profiles=profiles,
                brier_difference=interval(brier7 - brier8), risk_difference=interval(loss7 - loss8),
                mse_difference=interval(loss7**2 - loss8**2))


def rescore(lib, sample, power, report):
    issue = sample["issue"]
    day = issue // (24 * HOUR)
    day -= day.min()
    origins = np.searchsorted(np.unique(issue), issue)
    deviations = []
    wins = []

    def compare(x, y):
        if x is None or y is None:
            lib.check(x is y, "Interval mismatch")
            return
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-8)
        deviations.append(float(np.max(abs(np.asarray(x) - np.asarray(y)))))

    def paired(difference, entry, key):
        compare(difference.mean(), entry[key])
        ci = lib.intervals(day, 7, difference)
        compare(ci, entry["days7"])
        compare(lib.intervals(origins, 8, difference), entry["issues8"])
        return ci is not None and ci[0] > 0

    err = {}
    for k, forecast in power.items():
        loss = abs(forecast - sample["truth"][:, None, :])
        err[k] = loss.mean(axis=(1, 2))
        metric = report["scores"][k]
        compare(loss.mean(), metric["mae_kw"])
        compare(loss.mean(axis=(0, 1)), metric["by_hour"])
        compare(loss.mean(axis=(0, 2)), metric["by_delay"])
    for k in (*BASE, *CONTROLS):
        if paired(err[k] - err["calibrated"], report["contrasts"][k], "mean_kw"):
            wins.append(k)
    return dict(wins=wins, checks=len(deviations), max_difference=max(deviations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=["smoke", "dev"], required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from scripts import audit_paired_gain_v2 as lib
    from scripts import run_latency_voi_step1 as source
    from scripts import latency_voi_step1_lib as loader

    from scripts import audit_paired_gain_v7 as seven

    root = args.logs / "paired_gain_v8" / args.mode
    seventh = args.logs / "paired_gain_v7" / args.mode
    sixth = args.logs / "paired_gain_v6" / args.mode
    previous = args.logs / "paired_gain_v5" / args.mode
    fourth = args.logs / "paired_gain_v4" / args.mode
    third = args.logs / "paired_gain_v3" / args.mode
    keys = args.logs / "X2/x2_91d4d20/a/A/keys"
    smoke = args.mode == "smoke"
    report = json.loads((root / "results.json").read_bytes())
    lib.check(report["git"] == ["0634cc0924085f8e64d8fe0ba27fe806a25b8b4c", False], "Training commit")
    audit = dict(run=lib.archive(root), prior=lib.archive(seventh, report["source_sha256"]),
                 sixth=lib.archive(sixth, report["sixth_sha256"]),
                 fifth=lib.archive(previous, report["fifth_sha256"]),
                 fourth=lib.archive(fourth, report["fourth_sha256"]),
                 third=lib.archive(third, report["third_sha256"]), script_sha256=lib.digest(Path(__file__)), farms={})
    rules = dict(increment=("direct", "response", "selective", "forced"),
                 replace=BASE + ("forced", "half", "cap"), full=BASE + CONTROLS)
    rules.update({k: (k,) for k in CONTROLS})
    previous_meta = json.loads((previous / "results.json").read_bytes())["farms"]
    passed = {k: [] for k in rules}
    protocol = loader.lock_protocol(source.PROTOCOL, source.PROTOCOL_SHA256, report["protocol"])
    i0 = source.local_json("configs/i0_protocol.json", protocol["pins"]["protocol_files"]["configs/i0_protocol.json"])
    settings = source.settings(protocol, args.mode)
    settings["delays"] = (6, 9, 12, 15, 18)
    for farm, (_, rated) in lib.FARMS.items():
        meta = report["farms"][farm]
        inputs = source.prepare_farm(args.logs, farm, protocol, settings, i0)
        train = inputs["splits"]["train"]
        cutoff = int(inputs["splits"]["V1"]["issue"].min())
        hold = inputs["folds"][2]["holdout"]
        mature = train["issue"] <= cutoff - 5 * lib.HOUR
        b3 = source.subset(train, hold & mature)
        start = b3["issue"].min()
        prefix = train["issue"] <= start - 5 * HOUR
        lib.check(prefix.sum() == meta["train_windows"], "Curve sample size")
        lib.check(train["issue"][prefix].max() + 5 * HOUR == meta["gain_last_label"] <= start, "Curve cutoff")
        lib.check(previous_meta[farm]["gain_last_label"] <= start == meta["first_B3"], "Wind cutoff")
        lib.check(b3["issue"].max() + 5 * HOUR == meta["B3_last_label"] <= cutoff == meta["first_V1"], "B3 cutoff")
        seven.check_curve(inputs["rows"][train["idx"][prefix, -1]].astype(float), meta["curve"])
        params = json.loads((sixth / farm / "fit.json").read_bytes())
        temp = previous_meta[farm]["temperatures"]
        with np.load(root / farm / "policy.npz") as file:
            policy = dict(file)
        with np.load(seventh / farm / "policy.npz") as file:
            old_policy = dict(file)
        summary = {}
        for split in ("B3", "V1", "V2"):
            train_mode = split == "B3"
            sample = b3 if train_mode else inputs["splits"][split]
            folder = third if train_mode else fourth
            with np.load(folder / farm / f"{split}.npz") as old, np.load(previous / farm / f"{split}.npz") as wind:
                for key in ("issue", "turbines"):
                    np.testing.assert_array_equal(sample[key], old[key])
                    np.testing.assert_array_equal(sample[key], wind[key])
                power = {k: old[k].astype(float) for k in ("LUG", "direct")}
                raw = {k: wind[k] for k in temp}
                if not train_mode:
                    power.update({k: old[k].astype(float) for k in ("joint", "split", "tree")})
                    power["balanced"] = wind["balanced"]
            if train_mode:
                summary["forward"] = check_folds(inputs["rows"], sample, power, raw["LUG"],
                                                 temp["LUG"], meta, rated, policy)
                check_policy(policy, old_policy, rated)
                continue
            codes, _, _ = seven.replay(sample, inputs["rows"], power, raw, temp, params,
                                       meta["curve"], rated, False)
            cells = codes["response"]
            ref = lib.references(args.repo, keys, farm, split, smoke)
            for key in ("issue", "turbines", "truth", "times"):
                np.testing.assert_array_equal(ref[key], sample[key])
            for folder, names in [(sixth, ["response"]), (seventh, ["selective"]), (root, ["calibrated", *CONTROLS])]:
                with np.load(folder / farm / f"{split}.npz") as output:
                    for key in ("issue", "turbines"):
                        np.testing.assert_array_equal(ref[key], output[key])
                    if folder == seventh:
                        np.testing.assert_array_equal(cells, output["cells"])
                    for arm in names:
                        if folder != sixth:
                            index = old_policy if folder == seventh else policy
                            expected = power["direct"] + index[arm][cells]
                            np.testing.assert_array_equal(expected, output[arm])
                        power[arm] = output[arm]
            summary[split] = rescore(lib, ref, power, meta[split])
            summary[split]["diagnostics"] = analysis(ref, power, old_policy, policy, cells, rated, lib)
        audit["farms"][farm] = summary
        if not smoke:
            for k, controls in rules.items():
                if set(controls).issubset(summary["V2"]["wins"]):
                    passed[k].append(farm)
        del inputs, train
    audit["decisions"] = {k: dict(farms=v, decision="SMOKE" if smoke else ("PASS" if len(v) >= 2 else "STOP"))
                          for k, v in passed.items()}
    lib.check(audit["decisions"] == report["decisions"], "Decision mismatch")
    print(json.dumps(audit, allow_nan=False))


if __name__ == "__main__":
    main()
