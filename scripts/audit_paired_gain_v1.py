"""Re-score paired-gain v1 from archived development keys, independent of the fitting code."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FARMS = {"Kelmarsh": (6, 2050), "Penmanshiel": (14, 2050), "HoT": (21, 2300)}
HOUR = 3_600_000_000_000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def references(repo, keys, farm, split, smoke):
    ref = repo / "output/x2/x2_0f24875/a/A" / f"{farm}_cohorts.json"
    pinned = json.loads(ref.read_bytes())["keys"][split]
    with np.load(keys / f"{farm}_{split}.npz") as z:
        rows = {k: z[k] for k in ("issue", "turbines", "truth", "times", "anchor")}
    for name in ("issue", "turbines", "truth"):
        check(hashlib.sha256(rows[name].tobytes()).hexdigest() == pinned[name], f"X2 {farm} {split} {name}")
    issue = rows["issue"]
    np.testing.assert_array_equal(rows["times"], issue[:, None] + np.arange(1, 5) * HOUR)
    if smoke:
        keep = np.isin(issue, np.unique(issue)[:200])
        rows = {k: v[keep] for k, v in rows.items()}
    return rows


def intervals(index, width, delta):
    """Circular block sum using prefix differences. No calls into the training library."""
    size = int(index.max()) + 1
    if size < 2 * width:
        return None
    totals = np.column_stack([np.bincount(index, weights=delta), np.bincount(index)])
    cumulative = np.vstack([np.zeros(2), np.tile(totals, (2, 1)).cumsum(axis=0)])
    rng = np.random.default_rng(2024)
    blocks, remainder = divmod(size, width)
    start = rng.integers(size, size=(2000, blocks))
    sampled = (cumulative[start + width] - cumulative[start]).sum(axis=1)
    if remainder:
        start = rng.integers(size, size=2000)
        sampled += cumulative[start + remainder] - cumulative[start]
    valid = sampled[:, 1] > 0
    check(valid.sum() >= 1950, "Insufficient bootstrap support")
    return np.percentile(sampled[valid, 0] / sampled[valid, 1], [2.5, 97.5])


def rescore(predictions, keys, saved, candidate, required, rated):
    issue = keys["issue"]
    days = issue // (24 * HOUR)
    bins = [("days7", days - days.min(), 7), ("issues8", np.unique(issue, return_inverse=True)[1], 8)]
    errors = {}
    differences = []
    delay_differences = []
    replay = []
    for name, power in predictions.items():
        expected = saved["scores"][name]
        check(power.shape == (len(issue), 5, 4), name)
        err = np.abs(power.astype(float) - keys["truth"][:, None, :])
        errors[name] = err.mean(axis=(1, 2))
        differences.extend([abs(err.mean() - expected["mae_kw"]),
                            np.max(np.abs(err.mean(axis=(0, 1)) - expected["by_h_kw"]))])
        # These strided sums can accumulate round-off in the original float32 report.
        # Keep the independent discrepancy and reproduce that reduction separately.
        delay_gap = np.max(np.abs(err.mean(axis=(0, 2)) - expected["by_delay_kw"]))
        delay_differences.append(delay_gap)
        if delay_gap >= .001:
            import torch
            torch.set_num_threads(2)
            normalized = power / rated - keys["truth"][:, None, :] / rated
            reproduced = torch.from_numpy(np.abs(normalized) * rated).mean((0, 2)).numpy()
            np.testing.assert_allclose(reproduced, expected["by_delay_kw"], rtol=0, atol=.001)
            replay.append(name)
    passed = []
    for arm, contrast in saved["contrasts"].items():
        delta = errors[arm] - errors[candidate]
        differences.append(abs(delta.mean() - contrast["mean_kw"]))
        for key, index, width in bins:
            bounds = intervals(index, width, delta)
            if bounds is None:
                check(contrast[key] is None, key)
                continue
            differences.append(np.max(np.abs(bounds - contrast[key])))
            if key == "days7" and bounds[0] > 0:
                passed.append(arm)
    check(np.isfinite(differences).all() and max(differences) < .001, f"{candidate} mismatch {max(differences)}")
    check(np.isfinite(delay_differences).all(), "Nonfinite delay scores")
    return dict(max_error_kw=float(max(differences)), delay_max_error_kw=float(max(delay_differences)),
                delay_float32_replay=replay, all_controls=set(required).issubset(passed))


def audit_gain(folder, split, keys, row):
    with np.load(folder / f"{split}.npz") as z:
        for k in ("issue", "turbines"):
            np.testing.assert_array_equal(z[k], keys[k])
        bits = z["bit"]
        saved = row["scores"][split]
        np.testing.assert_array_equal(bits.sum(axis=0), saved["covered"])
        preds = {name: z[name] for name in saved["scores"]}
    a, b = preds["LG"].astype(float), preds["LUG"].astype(float)
    ref = np.asarray(row["reference_weights"])
    np.testing.assert_allclose((a + b) / 2, preds["half"], atol=.0005, rtol=0)
    for name, w in (("hour", ref[..., 0]), ("coverage", np.where(bits, ref[..., 2], ref[..., 1]))):
        np.testing.assert_allclose(a + w * (b - a), preds[name], atol=.0005, rtol=0)
    truth = keys["truth"][:, None, :].astype(float)
    # Descriptive only. These comparisons do not participate in either stopping rule.
    extra = {}
    for arm in ("paired", "unpaired"):
        with np.load(folder / f"{split}_{arm}_gain.npz") as diag:
            w = diag["weight"]
            check(np.isin(w, np.arange(5) / 4).all(), "Weight grid")
            np.testing.assert_allclose(a + w[:, :-1] * (b - a), preds[arm], atol=.0005, rtol=0)
            check(not (diag["cut_bit"] & ~bits[:, 0]).any(), "Mask added information")
            pairs = bits[:, 0].all(axis=1, keepdims=True) & ~diag["cut_bit"]
            saved_diag = row["diagnostics"][split][arm]
            check(pairs.sum() == saved_diag["pairs"] > 0, "Pair count")
            gain = np.abs(a - truth) - np.abs(b - truth)
            gain_cut = np.abs(diag["cut_base_kw"] - truth[:, 0]) - np.abs(diag["cut_obs_kw"] - truth[:, 0])
            estimate = diag["gain_kw"].astype(float)
            residual = estimate[:, :-1] - gain
            contrast = (estimate[:, -1] - gain_cut - residual[:, 0])[pairs]
            np.testing.assert_allclose([np.abs(residual).mean(), np.abs(contrast).mean()],
                                       [saved_diag["gain_mae_kw"], saved_diag["contrast_mae_kw"]], atol=.001)
            if arm == "paired":
                extra["paired_weight_share"] = [float(np.mean(w[:, :-1] == level)) for level in np.arange(5) / 4]
                extra["same_cycle_gain_difference_kw"] = float((gain_cut - gain[:, 0])[pairs].mean())
    result = rescore(preds, keys, saved, "paired", ["coverage", "unpaired", "LUG"], FARMS[folder.name][1])
    result.update(pairs=int(pairs.sum()), rows=len(bits), issues=len(np.unique(keys["issue"])))
    days = keys["issue"] // (24 * HOUR)
    for baseline, candidate in (("hour", "coverage"), ("LG", "LUG")):
        delta = (np.abs(preds[baseline] - truth) - np.abs(preds[candidate] - truth)).mean(axis=(1, 2))
        ci = intervals(days - days.min(), 7, delta)
        extra[f"{baseline}_minus_{candidate}"] = dict(mean_kw=float(delta.mean()),
                                                        days7=ci.tolist() if ci is not None else None)
    result["descriptive"] = extra
    return result, preds["paired"]

def audit_group(folder, split, keys, saved, initial, units, rated):
    issue = keys["issue"]
    _, counts = np.unique(issue, return_counts=True)
    rows = np.argsort(issue)[np.repeat(counts == units, counts)].reshape(-1, units)
    check(len(rows) == saved["complete"][split], "Complete rosters")
    if not len(rows):
        check(saved["decision"] == "NO_COMPLETE_ROSTER", "Missing roster decision")
        return None
    preds = {"input": initial}
    anchor = keys["anchor"][:, None, None]
    actual = keys["truth"][:, None, :] - anchor
    threshold = .30 * rated
    true_events = (actual >= threshold).astype(int) - (actual <= -threshold).astype(int)
    observed = np.stack([(true_events[rows] == sign).sum(1) for sign in (1, -1)], axis=-1)
    for arm in ("unit", "count", "consistent"):
        with np.load(folder / f"{split}_{arm}.npz") as z:
            for key in ("issue", "turbines"):
                np.testing.assert_array_equal(z[key], keys[key])
            preds[arm] = z["power_kw"]
            probs = z["probabilities"][rows].astype(float)
            np.testing.assert_allclose(probs.sum(-1), 1, atol=1e-6)
            if arm != "unit":
                direct = z["count_estimate"][rows].astype(float)
                np.testing.assert_allclose(np.ptp(direct, axis=1), 0., atol=.0001)
                gap = direct.mean(1) - probs[..., 1:].sum(1)
                total = np.abs(direct.mean(1) - observed).sum(-1).mean()
                target = saved["counts"][split][arm]
                np.testing.assert_allclose([total, np.abs(gap).sum(-1).mean() / units],
                                           [target["up_down_total_mae"], target["inconsistency"]], atol=.0001)
    result = rescore(preds, keys, saved["scores"][split], "consistent", ["input", "unit", "count"], rated)
    for name, power in preds.items():
        change = power - anchor
        alerts = (change >= threshold).astype(int) - (change <= -threshold).astype(int)
        hits = int(((alerts == true_events) & (alerts != 0)).sum())
        events = int((true_events != 0).sum()) * power.shape[1]
        issued = int((alerts != 0).sum())
        record = saved["events"][split][name]
        for key, value in dict(hits=hits, alerts=issued, events=events,
                               misses=events - hits, false_alarms=issued - hits).items():
            check(value == record[key], f"{folder.name} {split} {name} {key} {value} != {record[key]}")
        if events:
            amplitude = np.abs(np.abs(change.astype(float)) - np.abs(actual))
            np.testing.assert_allclose(amplitude.mean(1)[true_events[:, 0] != 0].mean(),
                                       record["amplitude_mae_kw"], atol=.001)
    return dict(result, rosters=len(rows), events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--keys", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    root = args.run
    manifest = json.loads((root / "sha256.json").read_bytes())
    actual = {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*")
              if p.is_file() and p != root / "sha256.json"}
    check(actual == manifest, "Output hash mismatch")
    report = json.loads((root / "results.json").read_bytes())
    check(report["mode"] in ("smoke", "dev") and report["seed"] == 2024, "Mode/seed")
    smoke = report["mode"] == "smoke"
    audit = dict(mode=report["mode"], manifest_sha256=digest(root / "sha256.json"),
                 artifacts=len(actual), audit_sha256=digest(Path(__file__)), farms={})
    for farm, (units, rated) in FARMS.items():
        row = report["farms"][farm]
        check(row["gain_last_label"] <= row["first_B3"] and row["train_pairs"] > 0, "Gain boundary")
        if row["group"]["complete"]["B3"]:
            check(row["group"]["last_label"] <= row["group"]["first_V1"], "Group boundary")
        for fit in row["fits"].values():
            check(fit["tail_last_label"] <= fit["first_forecast"] and
                  fit["prefix"]["fit_end"] + 5 * HOUR <= fit["prefix"]["tail_start"], "Early stopping boundary")
        audit["farms"][farm] = {}
        for split in ("V1", "V2"):
            keys = references(args.repo, args.keys, farm, split, smoke)
            gain, initial = audit_gain(root / farm, split, keys, row)
            group = audit_group(root / farm, split, keys, row["group"], initial, units, rated)
            audit["farms"][farm][split] = dict(gain=gain, group=group)
    for name, prefix in (("gain", ""), ("group", "group_")):
        passed = [f for f, scores in audit["farms"].items()
                  if not smoke and scores["V2"][name] and scores["V2"][name]["all_controls"]]
        decision = "SMOKE" if smoke else ("PASS" if len(passed) >= 2 else "STOP")
        check(passed == report[prefix + "passed_farms"] and decision == report[prefix + "decision"], name)
        audit[name] = dict(decision=decision, passed_farms=passed)
    print(json.dumps(audit, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
