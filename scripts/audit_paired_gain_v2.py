"""Re-score paired-gain v2 from archived development keys, independent of the fitting code."""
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


def archive(root, expected=None):
    file = root / "sha256.json"
    if expected:
        check(digest(file) == expected, "Source manifest")
    manifest = json.loads(file.read_bytes())
    actual = {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file() and p != file}
    check(manifest == actual, "Run hashes")
    return dict(files=len(manifest), sha256=digest(file))


def classify(change, rated):
    return np.where(change >= .30 * rated, 1, np.where(change <= -.30 * rated, -1, 0))


def diagnostics(old, split, pred, truth, jump, bit):
    """Descriptive slices only. Neither the jump label nor the oracle enters a prediction."""
    a, b = pred["LG"].astype(float), pred["LUG"].astype(float)
    y = truth[:, None, :]
    actual_gain = np.abs(y - a) - np.abs(y - b)
    with np.load(old / f"{split}_paired_gain.npz") as z:
        predicted_gain = z["gain_kw"][:, :5]
    bad = (np.sign(predicted_gain) != np.sign(actual_gain))
    left, right = np.minimum(a, b), np.maximum(a, b)
    result = dict(inside=float(((y >= left) & (y <= right)).mean()),
                  signs_agree=float(1 - bad.mean()),
                  error_corr=float(np.corrcoef(np.abs(y - a).ravel(), np.abs(y - b).ravel())[0, 1]),
                  mean_gap=float(np.abs(a - b).mean()),
                  out_of_segment=float(((pred["direct"] > right) | (pred["direct"] < left)).mean()))
    powers = {"LUG": b, "paired": pred["paired"], "direct": pred["direct"]}
    if (old / f"{split}_consistent.npz").is_file():
        with np.load(old / f"{split}_consistent.npz") as z:
            powers["v1_consistent"] = z["power_kw"]
        powers["assisted"] = pred["assisted"]
    for name, mask in [("events", jump), ("stable", ~jump), ("missing", ~bit), ("covered", bit)]:
        result[name] = {k: float(np.abs(y - v)[mask].mean()) for k, v in powers.items()} if mask.any() else {}
    return result


def posthoc(folder, pred, truth, issue):
    """Additional diagnostics requested after the stopping decisions were computed."""
    import lightgbm as lgb
    days = issue // (24 * HOUR)
    errors = {k: np.abs(p.astype(float) - truth[:, None, :]).mean(axis=(1, 2)) for k, p in pred.items()}
    result = {}
    for key in ("LUG", "paired", "coverage", "unpaired"):
        reduction = errors[key] - errors["solo"]
        bounds = intervals(days - days.min(), 7, reduction)
        result[key + "_minus_solo"] = dict(mean_kw=float(reduction.mean()),
                                            days7=bounds.tolist() if bounds is not None else None)
    for name, features in [("direct", 7), ("assisted", 2)]:
        if name not in pred:
            continue
        model = lgb.Booster(model_file=str(folder / f"{name}.txt"))
        count = model.feature_importance(importance_type="split")
        # design appends 7 LG/difference channels to direct, and 2 predicted shares to assisted.
        result[name] = dict(total_splits=int(count.sum()), added_splits=int(count[-features:].sum()))
    if "assisted" in pred:
        result["changed_share"] = float((pred["assisted"] != pred["unit"]).mean())
    return result


def rescore(folder, old, split, keys, saved, units, rated):
    with np.load(folder / f"{split}.npz") as z:
        for name in ("issue", "turbines"):
            np.testing.assert_array_equal(z[name], keys[name])
        share = z["share"]
        pred = {name: z[name] for name in saved["scores"]}
    with np.load(old / f"{split}.npz") as z:
        for name in ("LG", "LUG", "paired", "unpaired", "coverage"):
            np.testing.assert_array_equal(z[name], pred[name])
        bit = z["bit"]
    low, high = np.minimum(pred["LG"], pred["LUG"]), np.maximum(pred["LG"], pred["LUG"])
    np.testing.assert_array_equal(pred["projected"], np.median([low, pred["direct"], high], axis=0))
    issue, turbines = keys["issue"], keys["turbines"]
    truth = keys["truth"].astype(float)
    anchor = keys["anchor"].astype(float)
    check(len(np.unique(np.column_stack([issue, turbines]), axis=0)) == len(issue) == saved["windows"], "Keys")
    times, groups, counts = np.unique(issue, return_inverse=True, return_counts=True)
    check((counts <= units).all() and (counts == units).sum() == saved["complete"], "Rosters")
    actual = truth - anchor[:, None]
    categories = classify(actual, rated)
    jump = np.repeat((categories != 0)[:, None, :], 5, axis=1)
    check(jump.sum() == saved["events"], "Event total")
    days = issue // (24 * HOUR)
    errors, mismatch = {}, []
    for name, power in pred.items():
        check(power.shape == jump.shape and np.isfinite(power).all(), name)
        record = saved["scores"][name]
        err = np.abs(power.astype(float) - truth[:, None, :])
        errors[name] = err.reshape(len(issue), -1).mean(axis=1)
        mismatch.append(abs(record["mae_kw"] - errors[name].mean()))
        mismatch.append(np.max(np.abs(record["by_hour"] - err.reshape(-1, 4).mean(axis=0))))
        mismatch.append(np.max(np.abs(record["by_delay"] - err.mean(axis=2).mean(axis=0))))
        movement = power.astype(float) - anchor[:, None, None]
        alerts = classify(movement, rated)
        hits = ((alerts == categories[:, None, :]) & jump).sum()
        check(record["hits"] == hits and record["misses"] == jump.sum() - hits
              and record["false_alarms"] == (alerts != 0).sum() - hits, f"{name} events")
        if jump.any():
            amplitude = np.abs(np.abs(movement) - np.abs(actual[:, None, :]))
            np.testing.assert_allclose(amplitude[jump].mean(), record["amplitude_kw"], atol=.0005)
            np.testing.assert_allclose(err[jump].mean(), record["jump_kw"], atol=.0005)
        np.testing.assert_allclose(err[~jump].mean(), record["stable_kw"], atol=.0005)
    if share.size:
        check(np.all(share >= 0) and np.all(share.sum(axis=-1) <= 1.000001), "Population fractions")
        complete = np.flatnonzero(counts == units)
        total = []
        for t in complete:
            ids = np.flatnonzero(groups == t)
            np.testing.assert_allclose(np.ptp(share[ids], axis=0), 0., atol=1e-6)
            observed = np.stack([(categories[ids] == sign).sum(0) for sign in (1, -1)], axis=-1)
            total.append(np.abs(observed - share[ids[0]] * units).sum(-1).mean())
        if total:
            np.testing.assert_allclose(np.mean(total), saved["count_mae"], atol=1e-8)
    wins = {}
    for key, candidate in [("contrasts", "direct"), ("group", "assisted")]:
        wins[key] = []
        for control, record in saved.get(key, {}).items():
            delta = errors[control] - errors[candidate]
            mismatch.append(abs(delta.mean() - record["mean_kw"]))
            for block, idx, width in [("days7", days - days.min(), 7), ("issues8", groups, 8)]:
                bounds = intervals(idx, width, delta)
                if bounds is None:
                    check(record[block] is None, "Insufficient block length")
                else:
                    mismatch.append(np.max(np.abs(bounds - record[block])))
                    if block == "days7" and bounds[0] > 0:
                        wins[key].append(control)
    check(np.max(mismatch) < 1e-6, f"{folder.name} {split} mismatch {np.max(mismatch)}")
    return dict(max_discrepancy_kw=float(max(mismatch)), issues=len(times), wins=wins,
                posthoc=posthoc(folder, pred, truth, issue) if split == "V2" else {},
                diagnostics=diagnostics(old, split, pred, truth, jump, bit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=["smoke", "dev"], required=True)
    args = parser.parse_args()
    current = args.logs / "paired_gain_v2" / args.mode
    original = args.logs / "paired_gain_v1" / args.mode
    report = json.loads((current / "results.json").read_bytes())
    smoke = args.mode == "smoke"
    audit = dict(mode=args.mode, run=archive(current), prior=archive(original, report["source_sha256"]),
                 script_sha256=digest(Path(__file__)), farms={})
    keys_dir = args.logs / "X2/x2_91d4d20/a/A/keys"
    criteria = {"replace": {"LUG", "coverage", "paired", "unpaired"}, "two_paths": {"solo"},
                "augmentation": {"repeat", "real"}, "range": {"projected"}}
    criteria["full"] = set.union(*criteria.values())
    winners = {k: [] for k in (*criteria, "group")}
    for name, (units, rated) in FARMS.items():
        r = report["farms"][name]
        check(r["gain_last_label"] <= r["first_B3"] and r["B3_last_label"] <= r["first_V1"], "Maturity")
        check(r["replay_error_kw"] <= .0005, "First-version replay")
        audit["farms"][name] = {}
        for split in ("V1", "V2"):
            keys = references(args.repo, keys_dir, name, split, smoke)
            audit["farms"][name][split] = rescore(current / name, original / name, split, keys, r[split], units, rated)
        if smoke:
            continue
        wins = audit["farms"][name]["V2"]["wins"]
        for criterion, controls in criteria.items():
            if controls.issubset(wins["contrasts"]):
                winners[criterion].append(name)
        score = r["V2"]["scores"]
        if all((r["train_complete"], r["B3_complete"], r["V1"]["complete"], r["V2"]["complete"])):
            if set(wins["group"]) == {"direct", "unit"} and score["assisted"]["amplitude_kw"] < score["direct"]["amplitude_kw"]:
                winners["group"].append(name)
    for name, passed in winners.items():
        decision = "SMOKE" if smoke else ("PASS" if len(passed) >= 2 else "STOP")
        check(report["decisions"][name] == dict(decision=decision, farms=passed), name)
    audit["decisions"] = report["decisions"]
    print(json.dumps(audit, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
