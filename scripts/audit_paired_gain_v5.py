"""Replay V5 without importing the V5 estimator. Compare against pinned X2 truth."""
import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np

ARMS = ("L", "LU", "LG", "LUG")
BASE = ("LUG", "direct", "joint", "split", "tree")
CONTROLS = ("uncentered", "uniform", "absolute", "no_U", "no_G", "uncalibrated")
BETAS = np.arange(41) / 80
HOUR = 3600 * 10**9


def replay(models, inputs, sample, saved):
    """Independently construct one delay at a time from available issue-hour columns."""
    idx = sample["idx"]
    now = inputs["rows"][idx[:, -1]]
    t = sample["hidx"][:, -1]
    observed = [*now[:, :8].T, now[:, 20], now[:, 6] - now[:, 20], now[:, 7] - now[:, 0]]
    for lag in [1, 3, 6]:
        prev = inputs["rows"][idx[:, 23 - lag]]
        observed.extend([now[:, j] - prev[:, j] for j in (0, 20)])
    for arm in ARMS:
        local = observed.copy()
        if "U" in arm:
            local.extend(now[:, 8:20].T)
        x = np.repeat(np.column_stack(local), 4, axis=0)
        x = np.column_stack([x, np.tile([1, 2, 3, 4], len(idx))])
        if "G" not in arm:
            p = models[arm].predict(x.astype("f"), num_threads=3).astype("f")
            pred = np.repeat(p.reshape(-1, 1, 4, 3), 5, axis=1)
        else:
            pred = []
            for delay in (6, 9, 12, 15, 18):
                tab = inputs["tables"][inputs["vix"][f"d{delay}"]]
                current = tab["hist"][t].repeat(4)
                valid = tab["masks"][t][:, 6:10].ravel() > 0
                speed = tab["current"][t][:, 6:10].flatten()
                speed[~valid] = np.nan
                design = np.column_stack([x, tab["age"][t].repeat(4), current, valid, speed, speed - current])
                p = models[arm].predict(design.astype("f"), num_threads=3)
                pred.append(p.reshape(-1, 4, 3))
            pred = np.stack(pred, axis=1).astype("f")
        np.testing.assert_array_equal(pred, saved[arm])
        np.testing.assert_allclose(pred.sum(axis=-1), 1, atol=2e-7)


def softmax(p, temperature):
    weight = np.exp(np.log(p.astype(float)) / np.asarray(temperature)[..., None])
    return weight / weight.sum(axis=-1, keepdims=True)


def brier(p, y):
    actual = np.broadcast_to(y[:, None, :], p.shape[:-1])
    chosen = np.take_along_axis(p, np.minimum(actual, 2)[..., None], axis=-1)[..., 0]
    return np.where(actual < 3, 1 - 2 * chosen + (p * p).sum(axis=-1), 0.), chosen


def check_temperatures(saved, temperatures):
    for arm in ARMS:
        losses = [brier(softmax(saved[arm], t / 20), saved["labels"])[0].sum(axis=(0, 1))
                  for t in range(12, 33)]
        np.testing.assert_array_equal((12 + np.argmin(losses, axis=0)) / 20, temperatures[arm])


def check_slopes(issue, group, signal, error, chosen):
    """Rebuild the three support levels separately from individual errors."""
    prior = .1 * BETAS ** 2
    for divisor in (12, 3, 1):
        level = group // divisor
        result = []
        for j in range(12 // divisor):
            use = level == j
            weights = np.where(use, abs(signal), 0).sum(axis=(1, 2))
            volume = np.bincount(np.searchsorted(np.unique(issue), issue), weights)
            parent = prior if divisor == 12 else prior[j // (4 if divisor == 3 else 3)]
            if not volume.any():
                result.append(parent)
                continue
            n = volume.sum() ** 2 / (volume ** 2).sum()
            e = error[use]
            x = signal[use]
            loss = np.array([abs(e - b * x).sum() for b in BETAS])
            risk = (loss - loss[0]) / volume.sum()
            result.append(parent + n / (n + 128) * (risk - parent))
        prior = np.stack(result)
    np.testing.assert_array_equal(BETAS[prior.argmin(axis=1)], chosen)


def rebuild(meta, sample, saved, direct, anchor, rated, training):
    load = (anchor / rated >= .1).astype(int) + (anchor / rated >= .9)
    group = np.broadcast_to(load[:, None, None] + np.arange(4) * 3, direct.shape)
    cells = 2 * group + (anchor[:, None, None] < direct)
    probs = {k: softmax(saved[k], meta["temperatures"][k]) for k in ARMS}
    for arm in ("balanced", *CONTROLS):
        fit = meta["parameters"][arm]
        joint = {"no_G": "LU", "no_U": "LG"}.get(arm, "LUG")
        p = saved if arm == "uncalibrated" else probs
        trend = p[joint].astype(float) @ np.array([-1., 0., 1.])
        if arm != "absolute":
            trend -= p["L"].astype(float) @ np.array([-1., 0., 1.])
        q = 1.5 * p[joint].astype(float).max(axis=-1) - .5
        if arm == "uniform":
            q.fill(1.)
        z = rated * q * (trend - np.take(fit["center"], cells))
        if training:
            for j in range(24):
                mask = cells == j
                avg = 0.
                if arm != "uncentered" and q[mask].sum():
                    avg = np.average(trend[mask], weights=q[mask])
                    np.testing.assert_allclose(z[mask].mean(), 0, atol=1e-8)
                np.testing.assert_allclose(avg, fit["center"][j], atol=1e-10)
            check_slopes(sample["issue"], group, z, sample["truth"][:, None, :] - direct, fit["beta"])
        else:
            pred = direct + z * np.take(fit["beta"], group)
            np.testing.assert_allclose(pred, saved[arm], atol=1e-9, rtol=0)
    return probs


def grouped_ci(day, mask, delta, width=7):
    count = mask.sum(axis=(1, 2))
    amount = (delta * mask).sum(axis=(1, 2))
    n = int(day.max()) + 1
    if n < 2 * width:
        return None
    totals = np.stack([np.bincount(day, amount), np.bincount(day, count)])
    table = np.pad(np.tile(totals, 2).cumsum(axis=1), ((0, 0), (1, 0)))
    rng = np.random.default_rng(2024)
    full, rem = divmod(n, width)
    starts = rng.integers(n, size=(2000, full))
    sums = (table[:, starts + width] - table[:, starts]).sum(axis=2)
    if rem:
        idx = rng.integers(n, size=2000)
        sums += table[:, idx + rem] - table[:, idx]
    valid = sums[1] > 0
    if valid.sum() < 1950:
        return None
    return np.percentile(sums[0, valid] / sums[1, valid], [2.5, 97.5])


def rescore(sample, probs, saved, power, report):
    day = sample["issue"] // (24 * HOUR)
    day -= day.min()
    origins = np.unique(sample["issue"], return_inverse=True)[1]
    checked = []

    def verify(a, b):
        if a is None or b is None:
            if a is not b:
                raise ValueError("Missing estimate")
            return
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-8)
        checked.append(float(np.max(abs(np.asarray(a) - np.asarray(b)))))

    y = saved["labels"]
    valid = np.broadcast_to(y[:, None, :] < 3, saved["LUG"].shape[:-1])
    verify(report["wind_matched"], (y < 3).sum())
    wins = dict(direction=[], power=[])
    losses = {}
    for arm, p in dict(probs, raw=softmax(saved["LUG"], 1)).items():
        metric = report["wind"][arm]
        losses[arm], chosen = brier(p, y)
        hit = p.argmax(axis=-1) == y[:, None, :]
        confidence = p.max(axis=-1)
        verify(metric["brier"], losses[arm][valid].mean())
        verify(metric["logloss"], -np.log(chosen[valid]).mean())
        verify(metric["accuracy"], hit[valid].mean())
        verify([r["accuracy"] for r in metric["by_hour"]], hit.sum((0, 1)) / valid.sum((0, 1)))
        verify([r["brier"] for r in metric["by_hour"]], losses[arm].sum((0, 1)) / valid.sum((0, 1)))
        calibration = 0.
        for row in metric["bins"]:
            m = valid & (confidence >= row["bin"] / 10) & (confidence < (1 + row["bin"]) / 10)
            verify(m.sum(), row["count"])
            verify(hit[m].mean(), row["accuracy"])
            verify(confidence[m].mean(), row["confidence"])
            calibration += abs((hit[m] - confidence[m]).sum())
        verify(metric["ece"], calibration / valid.sum())

    truth = sample["truth"][:, None, :].astype(float)
    errors = {k: abs(v - truth) for k, v in power.items()}
    for k, err in errors.items():
        metric = report["scores"][k]
        verify(metric["mae_kw"], err.mean())
        verify(metric["by_hour"], err.mean((0, 1)))
        verify(metric["by_delay"], err.mean((0, 2)))
    for table, values, candidate, name, key, mask in [
        ("brier_gaps", losses, "LUG", "direction", "mean", valid),
        ("contrasts", errors, "balanced", "power", "mean_kw", np.ones_like(valid)),
    ]:
        for k, val in values.items():
            if k == candidate:
                continue
            gain = val - values[candidate]
            metric = report[table][k]
            ci = grouped_ci(day, mask, gain)
            verify(gain[mask].mean(), metric[key])
            verify(ci, metric["days7"])
            verify(grouped_ci(origins, mask, gain, 8), metric["issues8"])
            if ci is not None and ci[0] > 0:
                wins[name].append(k)
    return dict(wins=wins, checks=len(checked), max_difference=max(checked))


def diagnose(truth, wind, power, p, offset, issue):
    direct = power["direct"]
    shift = power["split"] - direct
    fifth = power["balanced"] - direct
    old_shift = direct - power["LUG"]
    residual = truth[:, None, :].astype(float) - direct
    adjustments = dict(fixed=offset, split=shift, demeaned=shift - offset, fifth=fifth)
    gain = {k: abs(residual) - abs(residual - d) for k, d in adjustments.items()}
    measured = np.broadcast_to(wind[:, None, :], shift.shape)
    valid = measured != 3
    prediction = p.argmax(axis=-1)
    confidence = p.max(axis=-1)
    day = issue // (24 * HOUR)
    day -= day.min()
    groups = dict(all=np.ones_like(shift, bool), down=measured == 0, stable=measured == 1, up=measured == 2,
                  high=valid & (confidence >= .7), low=valid & (confidence < .5),
                  pred_down=valid & (prediction == 0), pred_up=valid & (prediction == 2),
                  confident_down=valid & (prediction == 0) & (confidence >= .7),
                  confident_up=valid & (prediction == 2) & (confidence >= .7))
    result = {}
    for tag, mask in groups.items():
        if not mask.any():
            continue
        def mean(a):
            return float(a[mask].mean())
        v = mask & valid
        applied = mask & (fifth != 0)
        obj = dict(count=int(mask.sum()), need_up=mean(residual > 0), need_down=mean(residual < 0),
                   shift4=mean(shift), shift5=mean(fifth), abs_shift5=mean(abs(fifth)), raised4=mean(shift > 0),
                   positive4=mean(np.where(old_shift > 0, shift, 0.)),
                   negative4=mean(np.where(old_shift < 0, shift, 0.)),
                   correct5=float((fifth[applied] * residual[applied] > 0).mean()) if applied.any() else None,
                   active5=float(applied.sum() / mask.sum()),
                   gain_kw={k: mean(a) for k, a in gain.items()})
        if v.any():
            obj.update(accuracy=float((measured[v] == prediction[v]).mean()),
                       confidence=float(confidence[v].mean()))
        if tag in ("down", "stable", "up"):
            for method in ("split", "fixed", "fifth"):
                ci = grouped_ci(day, mask, gain[method])
                obj[method + "_days7"] = ci.tolist() if ci is not None else None
        result[tag] = obj
    matrix = np.bincount(3 * measured[valid] + prediction[valid], minlength=9).reshape(3, 3)
    return dict(groups=result, confusion=matrix.tolist(), offset=offset.tolist(),
                shift4=shift.mean((0, 1)).tolist(), shift5=fifth.mean((0, 1)).tolist())


def earlier_shift(b3, old, weights, prior, rated):
    """Check which sign of the second correction produced a persistent fourth shift."""
    direct = old["direct"].astype(float)
    shift = direct - old["LUG"]
    delta = shift * (weights[prior.slot(old, rated)] - 1)
    error = b3["truth"][:, None, :] - direct
    result = {}
    for key, mask in [("increase", shift > 0), ("decrease", shift < 0)]:
        if not mask.any():
            result[key] = dict(share=0., shift=None, need_up=None, delta=None, contribution=0.)
            continue
        result[key] = dict(share=float(mask.mean()), shift=float(shift[mask].mean()),
                           need_up=float((error[mask] > 0).mean()),
                           delta=float(delta[mask].mean()), contribution=float(np.where(mask, delta, 0).mean()))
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

    root = args.logs / "paired_gain_v5" / args.mode
    previous = args.logs / "paired_gain_v4" / args.mode
    third = args.logs / "paired_gain_v3" / args.mode
    keys = args.logs / "X2/x2_91d4d20/a/A/keys"
    smoke = args.mode == "smoke"
    report = json.loads((root / "results.json").read_bytes())
    lib.check(report["git"] == ["6814be1c59567aa00cddcd14a3e9bd235cfc0d15", False], "Training commit")
    audit = dict(run=lib.archive(root), prior=lib.archive(previous, report["source_sha256"]),
                 third=lib.archive(third, report["third_sha256"]), script_sha256=lib.digest(Path(__file__)), farms={})
    rules = dict(direction=("L", "LG", "LU"), calibration=("raw",), replace=BASE, full=BASE + CONTROLS)
    rules.update({k: (k,) for k in CONTROLS})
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
        time = np.unique(train["issue"][train["issue"] < start])
        cut = time[len(time) * 85 // 100]
        fit = train["issue"] + 5 * HOUR <= cut
        cal = source.subset(train, (train["issue"] >= cut) & (train["issue"] <= start - 5 * HOUR))
        lib.check(meta["train_windows"] == fit.sum() and meta["first_cal"] == cut, "Fit size")
        lib.check(train["issue"][fit].max() + 5 * HOUR == meta["fit_last_label"] <= cut, "Fit cutoff")
        lib.check(cal["issue"].max() + 5 * HOUR == meta["gain_last_label"] <= start == meta["first_B3"], "Cal cutoff")
        lib.check(b3["issue"].max() + 5 * HOUR == meta["B3_last_label"] <= cutoff == meta["first_V1"], "B3 cutoff")
        folder = root / farm
        models = {k: lgb.Booster(model_file=str(folder / f"{k}.txt")) for k in ARMS}
        summary = {}
        for split, sample in [("cal", cal), ("B3", b3), ("V1", inputs["splits"]["V1"]), ("V2", inputs["splits"]["V2"])]:
            with np.load(folder / f"{split}.npz") as file:
                saved = dict(file)
            for key in ("issue", "turbines"):
                np.testing.assert_array_equal(sample[key], saved[key])
            replay(models, inputs, sample, saved)
            if split != "B3":
                np.testing.assert_array_equal(prior.observed(sample, inputs), saved["labels"])
            if split == "cal":
                check_temperatures(saved, meta["temperatures"])
                continue
            anchor = inputs["rows"][sample["idx"][:, -1], 20]
            if split == "B3":
                with np.load(third / farm / "B3.npz") as file:
                    old = dict(file)
                with np.load(previous / farm / "weights.npz") as file:
                    summary["B3"] = earlier_shift(b3, old, file["split"], prior, rated)
                for key in ("issue", "turbines"):
                    np.testing.assert_array_equal(sample[key], old[key])
                rebuild(meta, sample, saved, old["direct"].astype(float), anchor, rated, True)
                continue
            x2 = lib.references(args.repo, keys, farm, split, smoke)
            for key in ("issue", "turbines", "truth", "times"):
                np.testing.assert_array_equal(x2[key], sample[key])
            np.testing.assert_allclose(x2["anchor"].ravel(), anchor, atol=.001, rtol=0)
            with np.load(previous / farm / f"{split}.npz") as file:
                for key in ("issue", "turbines"):
                    np.testing.assert_array_equal(x2[key], file[key])
                power = {k: file[k].astype(float) for k in BASE}
            power.update({k: saved[k] for k in ("balanced", *CONTROLS)})
            probs = rebuild(meta, sample, saved, power["direct"], anchor, rated, False)
            summary[split] = rescore(x2, probs, saved, power, meta[split])
            if split == "V1":
                offset = (power["split"] - power["direct"]).mean((0, 1))
            else:
                summary["analysis"] = diagnose(x2["truth"], saved["labels"], power, probs["LUG"], offset, x2["issue"])
        audit["farms"][farm] = summary
        if not smoke:
            for k, controls in rules.items():
                name = "direction" if k in ("direction", "calibration") else "power"
                if set(controls).issubset(summary["V2"]["wins"][name]):
                    passed[k].append(farm)
        del inputs, train
    audit["decisions"] = {k: dict(farms=v, decision="SMOKE" if smoke else ("PASS" if len(v) >= 2 else "STOP"))
                          for k, v in passed.items()}
    lib.check(audit["decisions"] == report["decisions"], "Decision mismatch")
    print(json.dumps(audit, allow_nan=False))


if __name__ == "__main__":
    main()
