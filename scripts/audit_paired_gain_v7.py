"""Reconstruct V7 payoff surfaces from exact absolute error differences and audit against X2."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = ("LUG", "direct", "joint", "split", "balanced", "response", "tree")
CONTROLS = ("forced", "mean", "fixed", "aligned", "ignore_wrong", "ignore_excess", "no_state", "local")
HOUR = 3600000000000


def check_curve(rows, curve):
    bins = np.floor(rows[:, 0] / .5)
    wind, kw = [], []
    peak = -np.inf
    for k in np.unique(bins):
        y = rows[bins == k, 20]
        if len(y) >= 20:
            peak = max(peak, np.percentile(y, 50))
            wind.append(.5 * k + .25)
            kw.append(peak)
    np.testing.assert_array_equal(wind, curve["wind"])
    np.testing.assert_array_equal(kw, curve["power"])
    np.testing.assert_allclose(np.percentile(rows[:, 5], 95), curve["rpm"])


def replay(sample, rows, power, raw, temperatures, params, curve, rated, train):
    last = rows[sample["idx"][:, -1]].astype(float)
    prev = rows[sample["idx"][:, -2]].astype(float)
    wind, kw, rpm, pitch = [last[:, k] for k in (0, 20, 5, 4)]
    low, mid, high = [np.interp(wind + d, curve["wind"], curve["power"]) for d in (-2, 0, 2)]
    state = (mid - kw >= rated / 5).astype(int) * 2
    state[(rpm < .25 * curve["rpm"]) | (pitch >= 30)] = 1
    sector = np.searchsorted([.1, .9], mid / rated, side="right")
    direct = power["direct"]
    probs = {}
    for k, temperature in temperatures.items():
        prob = np.exp(np.log(raw[k].astype(float)) / np.array(temperature)[:, None])
        probs[k] = prob / prob.sum(axis=-1, keepdims=True)
    codes = {}
    for arm in ("response", "local", "no_state"):
        coeff = params[arm]
        source = "L" if arm == "local" else "LUG"
        residual = probs[source][..., [0, 2]].copy()
        for h, model in enumerate(coeff["projection"]):
            a = [wind, kw, wind * wind, kw * kw, wind - prev[:, 0], kw - prev[:, 20],
                 last[:, 7] - wind, last[:, 6] - kw]
            if arm != "no_state":
                a.extend([pitch, rpm, state == 1, state == 2])
            x = np.repeat(np.stack(a, 1), 5, axis=0)
            base = direct[..., h]
            move = base - kw[:, None]
            extra = np.stack([base, base ** 2, move, abs(move), move.clip(min=0) ** 2,
                              move.clip(max=0) ** 2, power["LUG"][..., h] - base], axis=-1)
            x = np.hstack((x, extra.reshape(-1, 7)))
            u = (x - model["mean"]) / model["scale"]
            coef = np.asarray(model["coef"])
            fit = model["intercept"] + u @ coef
            residual[:, :, h] -= fit.reshape(-1, 5, 2)
            if train:
                scale = np.std(x, axis=0)
                np.testing.assert_allclose(model["scale"], np.where(scale < 1e-8, 1, scale))
                np.testing.assert_allclose(x.mean(axis=0), model["mean"], atol=1e-9)
                diff = residual[:, :, h].reshape(-1, 2)
                np.testing.assert_allclose(diff.mean(axis=0), 0, atol=1e-8)
                np.testing.assert_allclose(u.T @ diff / len(x), .002 * coef, rtol=0, atol=1e-8)
        z = (residual[..., 1] * np.maximum(high - mid, rated / 40)[:, None, None] -
             residual[..., 0] * np.maximum(mid - low, rated / 40)[:, None, None])
        strength = np.searchsorted([.015, .06], abs(z) / rated, side="right") + (z >= 0) * 3
        move = np.searchsorted([-.03, .03], (direct - kw[:, None, None]) / rated, side="right")
        p = probs[source]
        weather = np.argmax(p, axis=-1)
        weather[p[..., 0] >= .7] = 3
        weather[p[..., 2] >= .7] = 4
        code = 4 * strength + np.arange(4)
        code = 3 * code + sector[:, None, None]
        code = 3 * code + (state[:, None, None] if arm != "no_state" else 0)
        codes[arm] = (3 * code + move) * 5 + weather
    return codes, probs["LUG"], state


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
        if paired(err[k] - err["selective"], report["contrasts"][k], "mean_kw"):
            wins.append(k)
    return dict(wins=wins, checks=len(deviations), max_difference=max(deviations))


def verify_policy(sample, direct, indices, policy, rated):
    actions = rated * np.array([1, -1, 2, -2, 4, -4, 8, -8, 16, -16]) / 400
    e = (sample["truth"][:, None, :] - direct).ravel()
    clock = np.repeat(sample["issue"], 20)
    cuts = np.array([part[-1] for part in np.array_split(np.unique(clock), 5)])
    block = np.searchsorted(cuts, clock)
    ids = np.arange(3240)
    routes = [ids // 540, ids // 135, ids // 15, ids // 135 * 15 + ids % 15, ids]
    prior = np.zeros((10, 4))
    prior[:, 0] = abs(actions) / 2
    prior[:, 1] = abs(actions) / 2
    prior[:, 2] = actions ** 2 / rated
    prior[:, 3] = abs(actions) * (.5 - .75 * abs(actions) / rated)
    maximum = 0.
    for mode, code in indices.items():
        table = policy["table_" + mode]
        slot = code.ravel()
        bin_id = slot + 3240 * block
        count = np.bincount(bin_id, minlength=16200).reshape(5, -1)
        sums = np.empty((5, 3240, 10, 4))
        for j, a in enumerate(actions):
            improvement = abs(e) - abs(e - a)
            same = np.sign(e) == np.sign(a)
            gross = abs(a) * same
            harm = abs(a) * (~same)
            for i, term in enumerate([gross, harm, gross - harm - improvement, improvement.clip(min=0)]):
                sums[:, :, j, i] = np.bincount(bin_id, term, minlength=16200).reshape(5, -1)
        squares = []
        for route in routes:
            groups = route[slot]
            order = np.lexsort((clock, groups))
            start = np.r_[0, np.flatnonzero((np.diff(groups[order]) != 0) | (np.diff(clock[order]) != 0)) + 1]
            freq = np.diff(np.r_[start, len(clock)])
            width = route.max() + 1
            index = order[start]
            loc = block[index] * width + groups[index]
            squares.append(np.bincount(loc, freq ** 2, minlength=5 * width).reshape(5, -1))
        for trial, recorded in enumerate(table):
            mask = np.arange(5) != trial - 1
            totals = sums[mask].sum(axis=0)
            volume = count[mask].sum(axis=0)

            def pool(i, parent):
                route = routes[i]
                size = route.max() + 1
                n = np.bincount(route, volume, minlength=size)
                sq = squares[i][mask].sum(axis=0)
                m = n ** 2 / np.maximum(sq, 1)
                values = np.stack([np.bincount(route, col, minlength=size)
                                   for col in totals.reshape(3240, -1).T], axis=1).reshape(size, 10, 4)
                mean = values / np.maximum(1, n)[:, None, None]
                support = m[route, None, None]
                return (support * mean[route] + 128 * parent) / (support + 128)

            broad = pool(1, pool(0, prior))
            expected = pool(4, (pool(2, broad) + pool(3, broad)) / 2)
            np.testing.assert_allclose(recorded, expected, atol=1e-8, rtol=0)
            maximum = max(maximum, float(abs(recorded - expected).max()))
        gain, cost, excess, _ = table.transpose(3, 0, 1, 2)
        for arm in (("selective", *CONTROLS[:-2]) if mode == "response" else (mode,)):
            utility = gain.copy()
            if arm != "ignore_wrong":
                utility -= cost
            if arm != "ignore_excess":
                utility -= excess
            objective = np.round(utility[0] if arm == "mean" else np.min(utility, axis=0), 10)
            if arm == "aligned":
                objective[:1620, ::2] = -np.inf
                objective[1620:, 1::2] = -np.inf
            if arm == "fixed":
                objective[:, :4] = -np.inf
                objective[:, 6:] = -np.inf
            pick = np.argsort(-objective, axis=1, kind="stable")[:, 0]
            best = objective[ids, pick]
            selected = actions[pick]
            if arm != "forced":
                selected[best <= 0] = 0.
            np.testing.assert_allclose(selected, policy[arm], atol=1e-10, rtol=0)
            if arm == "selective":
                np.testing.assert_allclose(best, policy["score"], atol=1e-9)
                np.testing.assert_array_equal(table[0, ids, pick], policy["stats"])
    return maximum


def diagnostics(ref, power, p, state, policy, ids, rated, lib):
    base = power["direct"]
    e = ref["truth"][:, None, :] - base
    shifts = {k: power[k] - base for k in ("balanced", "response", "selective", "forced")}
    a, b, chosen, proposal = shifts.values()
    accepted = chosen != 0
    np.testing.assert_array_equal(accepted, policy["score"][ids] > 0)
    np.testing.assert_array_equal(chosen[accepted], proposal[accepted])
    result = dict(transitions={}, models={}, slices={})
    days = ref["issue"] // (24 * HOUR)
    days -= days.min()

    def contribution(values):
        window = values.mean(axis=(1, 2))
        bounds = lib.intervals(days, 7, window)
        return dict(mean_kw=float(window.mean()), days7=None if bounds is None else bounds.tolist())

    def wrong(d):
        return np.where(d * e <= 0, abs(d), 0.)

    def gain(d):
        return abs(e) - abs(e - d)

    changes = dict(start=(b != 0) & (a == 0), stop=(a != 0) & (b == 0), flip=a * b < 0,
                   grow=(a * b > 0) & (abs(b) > abs(a)), shrink=(a * b > 0) & (abs(b) <= abs(a)),
                   idle=(a == 0) & (b == 0))
    np.testing.assert_array_equal(sum(m.astype(int) for m in changes.values()), np.ones_like(e))
    for name, mask in changes.items():
        result["transitions"][name] = dict(share=float(mask.mean()),
            wrong=float(((wrong(b) - wrong(a)) * mask).mean()), net=float(((gain(b) - gain(a)) * mask).mean()))
    for k, d in shifts.items():
        correct = np.where(d * e > 0, abs(d), 0.)
        overshoot = 2 * np.maximum(0, correct - abs(e))
        np.testing.assert_allclose(correct - wrong(d) - overshoot, gain(d), atol=1e-9)
        active = d != 0
        loss = active & (d * e <= 0)
        result["models"][k] = dict(rate=float(active.mean()), wrong=float(wrong(d).mean()),
            gross=float(correct.mean()), excess=float(overshoot.mean()), gain=float(gain(d).mean()),
            avg_action=float(abs(d[active]).mean()) if active.any() else None,
            cost_per_wrong=float(abs(d[loss]).mean()) if loss.any() else None,
            wrong_rate=float((d[active] * e[active] < 0).mean()) if active.any() else None)
    expected = policy["stats"][ids]
    estimated = expected[..., 0] - expected[..., 1] - expected[..., 2]
    forecast = policy["score"][ids]
    success = gain(proposal)
    missed = np.maximum(success, 0.) * (~accepted)
    avoided = np.maximum(-success, 0.) * (~accepted)
    np.testing.assert_allclose(gain(chosen) - success, avoided - missed, atol=1e-9)
    result.update(avoided=float(avoided.mean()), missed=float(missed.mean()),
                  random_gain=float(accepted.mean() * success.mean()))
    v6, v7 = gain(b), gain(chosen)
    result["extra_cost_v6"] = contribution(wrong(b) - wrong(a))
    result["extra_gross_v6"] = contribution(wrong(a) - wrong(b) + abs(b) - abs(a))
    result["extra_cost_v7"] = contribution(wrong(chosen) - wrong(b))
    result["vs_random_fixed_rate"] = contribution(v7 - accepted.mean() * success)
    right = np.where(e * proposal > 0, abs(proposal), 0)
    groups = dict(all=np.ones_like(e, bool), accept=accepted, reject=~accepted, up=p[..., 2] >= .7,
                  down=p[..., 0] >= .7, propose_up=proposal > 0, propose_down=proposal < 0)
    for i in range(4):
        groups[f"h{i+1}"] = np.broadcast_to(np.arange(4) == i, e.shape)
        groups[f"score{i}"] = np.digitize(forecast, [0, 1, 5], right=True) == i
    for i in range(3):
        groups[f"state{i}"] = np.broadcast_to(state[:, None, None] == i, e.shape)
    for amount in [1, 2, 4, 8, 16]:
        groups[f"amount{amount}"] = np.isclose(abs(proposal), rated * amount / 400)
    for name, mask in groups.items():
        if not mask.any():
            continue

        def avg(x):
            return float(x[mask].mean())

        rows = mask.any(axis=(1, 2))
        result["slices"][name] = dict(n=int(mask.sum()), rate=avg(accepted), accuracy=avg(e * proposal > 0),
            origins=len(np.unique(ref["issue"][rows])), turbines=len(np.unique(ref["turbines"][rows])),
            contribution_vs_v6=contribution((v7 - v6) * mask),
            proposal_hurts=avg(success < 0), right_but_hurts=avg((right > 0) & (success < 0)),
            expected_accuracy=avg(expected[..., 0] / abs(proposal)), expected_gain=avg(estimated),
            predicted_win=avg(expected[..., 3]), predicted_harm=avg(expected[..., 3] - estimated),
            expected_gross=avg(expected[..., 0]), expected_wrong=avg(expected[..., 1]),
            expected_excess=avg(expected[..., 2]), gross=avg(right), wrong=avg(wrong(proposal)),
            excess=avg(2 * np.maximum(right - abs(e), 0)), actual_gain=avg(success),
            win=avg(np.maximum(0, success)), harm=avg(np.maximum(0, -success)), score=avg(forecast),
            v6=avg(v6), v7=avg(v7), mean_action=avg(abs(chosen)))
    return result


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

    root = args.logs / "paired_gain_v7" / args.mode
    sixth = args.logs / "paired_gain_v6" / args.mode
    previous = args.logs / "paired_gain_v5" / args.mode
    fourth = args.logs / "paired_gain_v4" / args.mode
    third = args.logs / "paired_gain_v3" / args.mode
    keys = args.logs / "X2/x2_91d4d20/a/A/keys"
    smoke = args.mode == "smoke"
    report = json.loads((root / "results.json").read_bytes())
    lib.check(report["git"] == ["6ebd494dd4cccf9d700ed22ef5f6d549b539ac9d", False], "Training commit")
    audit = dict(run=lib.archive(root), prior=lib.archive(sixth, report["source_sha256"]),
                 fifth=lib.archive(previous, report["fifth_sha256"]),
                 fourth=lib.archive(fourth, report["fourth_sha256"]),
                 third=lib.archive(third, report["third_sha256"]), script_sha256=lib.digest(Path(__file__)), farms={})
    rules = dict(increment=("direct", "response", "forced"), replace=BASE + ("forced",), full=BASE + CONTROLS)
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
        check_curve(inputs["rows"][train["idx"][prefix, -1]].astype(float), meta["curve"])
        params = json.loads((sixth / farm / "fit.json").read_bytes())
        temp = previous_meta[farm]["temperatures"]
        with np.load(root / farm / "policy.npz") as file:
            policy = dict(file)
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
            codes, prob, state = replay(sample, inputs["rows"], power, raw, temp, params,
                                        meta["curve"], rated, train_mode)
            if train_mode:
                summary["max_table_error"] = verify_policy(sample, power["direct"], codes, policy, rated)
                continue
            ref = lib.references(args.repo, keys, farm, split, smoke)
            for key in ("issue", "turbines", "truth", "times"):
                np.testing.assert_array_equal(ref[key], sample[key])
            with np.load(sixth / farm / f"{split}.npz") as old, np.load(root / farm / f"{split}.npz") as output:
                for key in ("issue", "turbines"):
                    np.testing.assert_array_equal(ref[key], old[key])
                    np.testing.assert_array_equal(ref[key], output[key])
                power["response"] = old["response"]
                np.testing.assert_array_equal(codes["response"], output["cells"])
                for arm in ("selective", *CONTROLS):
                    idx = codes[arm] if arm in ("no_state", "local") else codes["response"]
                    restored = power["direct"] + np.take(policy[arm], idx)
                    np.testing.assert_array_equal(restored, output[arm])
                    power[arm] = restored
            summary[split] = rescore(lib, ref, power, meta[split])
            if split == "V2":
                summary["analysis"] = diagnostics(ref, power, prob, state, policy, codes["response"], rated, lib)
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
