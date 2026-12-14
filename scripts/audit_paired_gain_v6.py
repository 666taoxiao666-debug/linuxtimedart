"""Check the V6 ridge normal equations, pooled MAE optima and X2 scores independently."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = ("LUG", "direct", "joint", "split", "balanced", "tree")
CONTROLS = ("no_power", "unprojected", "flat", "no_state", "local", "no_U", "no_G", "uncalibrated")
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


def check_beta(issue, codes, z, e, arm, beta):
    """Accumulate losses per group, recomputing support from unique origins at every level."""
    grid = np.arange(41) * .025
    risk = np.tile(.1 * grid ** 2, (36, 1))
    origins = np.repeat(np.searchsorted(np.unique(issue), issue), 20)
    code = codes.flatten()
    mass = abs(z.ravel())
    delta = np.column_stack([np.bincount(code, (abs(e - b * z) - abs(e)).ravel(), minlength=36)
                             for b in grid])
    for size in (36, 9, 3, 1):
        if (arm == "flat" and size == 3) or (arm == "no_state" and size == 1):
            continue
        n = 36 // size
        bins = origins * n + code // size
        sums = np.bincount(bins, weights=mass, minlength=(origins.max() + 1) * n).reshape(-1, n)
        for j, vol in enumerate(sums.T):
            if not vol.any():
                continue
            selected = slice(j * size, (j + 1) * size)
            eff = vol.sum() ** 2 / (vol ** 2).sum()
            avg = delta[selected].sum(axis=0) / vol.sum()
            risk[selected] += eff / (128 + eff) * (avg - risk[selected])
    np.testing.assert_allclose(grid[risk.argmin(axis=1)], beta, atol=1e-10)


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
    probs["raw"] = raw["LUG"].astype(float)
    probs["raw"] /= probs["raw"].sum(axis=-1, keepdims=True)
    errors = {}
    for arm in ("response", *CONTROLS):
        coeff = params[arm]
        source = {"local": "L", "no_U": "LG", "no_G": "LU", "uncalibrated": "raw"}.get(arm, "LUG")
        residual = probs[source][..., [0, 2]].copy()
        for h, model in enumerate(coeff["projection"]):
            a = [wind, kw, wind * wind, kw * kw, wind - prev[:, 0], kw - prev[:, 20],
                 last[:, 7] - wind, last[:, 6] - kw]
            if arm != "no_state":
                a.extend([pitch, rpm, state == 1, state == 2])
            x = np.repeat(np.stack(a, 1), 5, axis=0)
            if arm != "no_power":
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
        if arm in ("response", "no_power"):
            errors[arm] = np.mean(residual ** 2, axis=-1)
        dec = np.maximum(mid - low, rated / 40)
        inc = np.maximum(high - mid, rated / 40)
        if arm == "flat":
            dec.fill(.2 * rated)
            inc.fill(.2 * rated)
        z = residual[..., 1] * inc[:, None, None] - residual[..., 0] * dec[:, None, None]
        group = np.zeros_like(state)
        if arm != "flat":
            group += sector * 3
        if arm != "no_state":
            group += state
        codes = np.broadcast_to(group[:, None, None] + 9 * np.arange(4), z.shape)
        if train:
            check_beta(sample["issue"], codes, z, sample["truth"][:, None, :] - direct, arm, coeff["beta"])
        else:
            restored = direct + z * np.asarray(coeff["beta"])[codes]
            np.testing.assert_allclose(restored, power[arm], rtol=0, atol=1e-8)
    return errors, probs["LUG"], state, sector


def rescore(lib, sample, power, mse, report):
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
        if paired(err[k] - err["response"], report["contrasts"][k], "mean_kw"):
            wins.append(k)
    for k, values in mse.items():
        compare(values.mean(), report["overlap"][k])
    change = (mse["no_power"] - mse["response"]).reshape(len(issue), -1).mean(axis=1)
    overlap = paired(change, report["overlap"], "mse_difference")
    return dict(wins=wins, checks=len(deviations), max_difference=max(deviations), overlap=bool(overlap))


def diagnose(sample, power, labels, p, state, sector, rated):
    base = power["direct"]
    move = base - sample["anchor"][:, None, None]
    e = sample["truth"][:, None, :] - base
    actual = np.broadcast_to(labels[:, None, :], e.shape)
    high = dict(up=(p[..., 2] >= .7), down=(p[..., 0] >= .7))
    groups = dict(all=np.ones_like(base, bool), **high)
    for direction, index in [("down", 0), ("up", 2)]:
        matched = high[direction] & (actual < 3)
        groups[direction + "_matched"] = matched
        groups[direction + "_hit"] = matched & (actual == index)
        groups[direction + "_miss"] = matched & (actual != index)
    load = np.digitize(sample["anchor"] / rated, [.1, .9])
    for kind, ids in [("load", load), ("curve", sector), ("state", state)]:
        for i in range(3):
            m = np.broadcast_to(ids[:, None, None] == i, e.shape)
            groups[f"{kind}{i}"] = m
            for trend, mask in high.items():
                groups[f"{trend}_{kind}{i}"] = mask & m
    for h in range(4):
        groups[f"h{h + 1}"] = np.broadcast_to(np.arange(4) == h, e.shape)
    result = {}
    for k, mask in groups.items():
        if not mask.any():
            continue
        valid = mask & (actual < 3)
        y = e[mask]
        item = dict(n=int(mask.sum()), origins=len(np.unique(sample["issue"][mask.any(axis=(1, 2))])),
                    matched=int(valid.sum()), median_move=float(np.median(move[mask])),
                    median_error=float(np.median(y)), need_up=float((y > 0).mean()),
                    wind_hit=float((p.argmax(axis=-1)[valid] == actual[valid]).mean()) if valid.any() else None)
        for version in ("balanced", "response"):
            d = (power[version] - base)[mask]
            right = np.where(d * y > 0, abs(d), 0.)
            wrong = np.where(d * y < 0, abs(d), 0.)
            zero = np.where(y == 0, abs(d), 0.)
            excess = 2 * (right - abs(y)).clip(min=0)
            gain = abs(y) - abs(y - d)
            np.testing.assert_allclose(gain, right - wrong - zero - excess, atol=1e-8)
            item[version] = dict(adjustment=float(d.mean()), abs_change=float(abs(d).mean()),
                                 active=float((d != 0).mean()), right=float(right.mean()),
                                 wrong=float(wrong.mean()), tie=float(zero.mean()),
                                 overshoot=float(excess.mean()), gain=float(gain.mean()))
        new_loss = abs(sample["truth"][:, None, :] - power["response"])[mask]
        for control in ("no_power", "no_state", "flat"):
            reference = power[control][mask] - base[mask]
            item[control] = float((abs(y - reference) - new_loss).mean())
        result[k] = item
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=["smoke", "dev"], required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from scripts import audit_paired_gain_v2 as lib
    from scripts import audit_paired_gain_v4 as prior
    from scripts import run_latency_voi_step1 as source
    from scripts import latency_voi_step1_lib as loader

    root = args.logs / "paired_gain_v6" / args.mode
    previous = args.logs / "paired_gain_v5" / args.mode
    fourth = args.logs / "paired_gain_v4" / args.mode
    third = args.logs / "paired_gain_v3" / args.mode
    keys = args.logs / "X2/x2_91d4d20/a/A/keys"
    smoke = args.mode == "smoke"
    report = json.loads((root / "results.json").read_bytes())
    lib.check(report["git"] == ["79b3efb2aa10fdb7bf2a4942c44bb30eef51691b", False], "Training commit")
    audit = dict(run=lib.archive(root), prior=lib.archive(previous, report["source_sha256"]),
                 fourth=lib.archive(fourth, report["fourth_sha256"]),
                 third=lib.archive(third, report["third_sha256"]), script_sha256=lib.digest(Path(__file__)), farms={})
    rules = dict(increment=("direct", "balanced"), replace=BASE, full=BASE + CONTROLS)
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
        params = json.loads((root / farm / "fit.json").read_bytes())
        temp = previous_meta[farm]["temperatures"]
        summary = {"beta": params["response"]["beta"]}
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
                    labels = wind["labels"]
            if not train_mode:
                with np.load(root / farm / f"{split}.npz") as file:
                    for k in ("issue", "turbines"):
                        np.testing.assert_array_equal(sample[k], file[k])
                    power.update({k: file[k] for k in ("response", *CONTROLS)})
            mse, prob, state, sector = replay(sample, inputs["rows"], power, raw, temp, params,
                                              meta["curve"], rated, train_mode)
            if not train_mode:
                ref = lib.references(args.repo, keys, farm, split, smoke)
                for key in ("issue", "turbines", "truth", "times"):
                    np.testing.assert_array_equal(ref[key], sample[key])
                np.testing.assert_allclose(ref["anchor"], inputs["rows"][sample["idx"][:, -1], 20], atol=.001, rtol=0)
                np.testing.assert_array_equal(labels, prior.observed(sample, inputs))
                summary[split] = rescore(lib, ref, power, mse, meta[split])
                if split == "V2":
                    summary["groups"] = diagnose(ref, power, labels, prob, state, sector, rated)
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
