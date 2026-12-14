"""Rebuild signed loss surfaces independently and rescore from X2 development truth."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = ("LUG", "direct", "solo", "joint", "tree")
ARMS = ("veto", "positive", "signed3", "shared", "no_sign", "no_weather", "naive")
SHAPE = (4, 2, 4, 4, 4, 3)
GRID = np.linspace(-2, 2, 33)


def slot(data, rated):
    c = data["direct"] - data["LUG"]
    group = data["gfs"] * 2 + (c > 0)
    for key in ("hour", "wind", "load"):
        group = 4 * group + data[key]
    return group * 3 + np.searchsorted([.005, .015], abs(c) / rated, side="right")


def rebuild(data, y, rated, weights):
    """Compute both absolute losses directly. Recover their odd and even parts afterwards."""
    slots = slot(data, rated).flatten()
    base = data["LUG"].astype(float)
    e = (y[:, None, :] - base).flatten()
    c = (data["direct"] - base).flatten()
    time = np.repeat(data["issue"], 20)
    g, sign, hour, wind, load, mag = np.indices(SHAPE).reshape(6, -1)
    old = abs(e)
    count = len(g)
    gains = np.column_stack([np.bincount(slots, old - abs(e - w * c), minlength=count) for w in GRID])

    def smooth(labels, parent):
        n = int(labels.max()) + 1
        index = labels[slots]
        order = np.lexsort((time, index))
        level = index[order]
        start = np.r_[0, np.flatnonzero((np.diff(level) != 0) | (np.diff(time[order]) != 0)) + 1]
        exposure = np.add.reduceat(abs(c[order]), start)
        total = np.bincount(level[start], exposure, minlength=n)
        square = np.bincount(level[start], exposure ** 2, minlength=n)
        support = total ** 2 / np.where(square > 0, square, 1)
        sums = np.column_stack([np.bincount(labels, col, minlength=n) for col in gains.T])
        means = sums / np.where(total > 0, total, 1)[:, None]
        mass = support[labels, None]
        return (mass * means[labels] + 128 * parent) / (mass + 128), support

    root, _ = smooth(np.zeros_like(g), .2 * GRID - .1 * GRID ** 2)
    direction = 2 * g + sign
    broad, _ = smooth(direction, root)
    children = [smooth(4 * direction + k, broad)[0] for k in (hour, wind, load)]
    directional = np.mean(children, axis=0)
    level = mag * 4 + hour
    scale, _ = smooth(level, root)
    costs, _ = smooth(level * 4 + load, scale)
    odd = (directional - directional[:, ::-1]) / 2
    even = (costs + costs[:, ::-1]) / 2
    objective, eff = smooth(np.arange(count), odd + even)
    np.testing.assert_allclose(weights["support"], eff, rtol=1e-10, atol=1e-9)
    regret = {}
    for arm, scores in (("split", objective), ("positive", objective[:, 16:])):
        chosen = np.searchsorted(GRID, weights[arm])
        gap = scores.max(1) - objective[np.arange(count), chosen]
        np.testing.assert_allclose(gap, 0., atol=1e-9)
        regret[arm] = float(np.max(abs(gap)))
    np.testing.assert_array_equal(weights["veto"], np.maximum(0, weights["split"]))
    return dict(max_regret=regret, occupied=int((eff > 0).sum()), origins=len(np.unique(time)))


def observed(sample, inputs):
    """After forecasting only: same turbine, exact target hour, within this development segment."""
    speed = inputs["rows"][sample["idx"][:, -1], 0]
    lookup = {}
    hour = 3_600_000_000_000
    for unit, issue, indices in zip(sample["turbines"], sample["issue"], sample["idx"]):
        for lag, index in enumerate(indices[::-1]):
            key = (unit, issue - lag * hour)
            lookup[key] = index
    future = np.full(sample["times"].shape, np.nan)
    for i, (unit, times) in enumerate(zip(sample["turbines"], sample["times"])):
        for j, t in enumerate(times):
            index = lookup.get((unit, t))
            if index is not None:
                row = inputs["rows"][index]
                if abs(float(row[20]) - sample["truth"][i, j]) > .001:
                    raise ValueError("Observed wind and target power timestamps disagree")
                future[i, j] = row[0]
    change = future - speed[:, None]
    return np.where(np.isfinite(change), np.digitize(change, [-1, 1]), 3)


def rescore(lib, prior, saved, data, x2, forecast, weights, rated, observed_wind, old_slots):
    issue = x2["issue"]
    for key in ("issue", "turbines"):
        np.testing.assert_array_equal(x2[key], forecast[key])
    for k in BASE:
        np.testing.assert_array_equal(data[k], forecast[k])
    base = data["LUG"].astype(float)
    shift = data["direct"] - base
    for k in ("split", *ARMS):
        ids = old_slots if k == "signed3" else slot(data, rated)
        np.testing.assert_array_equal(base + weights[k][ids] * shift, forecast[k])
    y = x2["truth"][:, None, :].astype(float)
    err = {k: abs(y - forecast[k]) for k in (*BASE, *ARMS, "split")}
    daily = issue // (lib.HOUR * 24)
    daily -= daily.min()
    position = np.searchsorted(np.unique(issue), issue)
    wins, gaps = [], []

    def verify(x, value):
        if x is None or value is None:
            lib.check(x is value, "Missing interval")
            return
        delta = np.asarray(x) - np.asarray(value)
        np.testing.assert_allclose(delta, 0., atol=1e-9)
        gaps.append(float(np.max(abs(delta))))

    for k, errors in err.items():
        row = saved["scores"][k]
        verify(row["mae_kw"], errors.mean())
        verify(row["by_hour"], [errors[:, :, h].mean() for h in range(4)])
        verify(row["by_delay"], [errors[:, d].mean() for d in range(5)])
        if k != "split":
            diff = (errors - err["split"]).reshape(len(issue), 20).mean(1)
            ci = lib.intervals(daily, 7, diff)
            ref = saved["contrasts"][k]
            verify(ref["mean_kw"], diff.mean())
            verify(ref["days7"], ci)
            verify(ref["issues8"], lib.intervals(position, 8, diff))
            if ci is not None and ci[0] > 0:
                wins.append(k)

    changed = forecast["split"] - base
    wrong = np.sign(y - base) * np.sign(shift) < 0
    right = np.sign(y - base) * np.sign(shift) > 0
    reverse = np.sign(shift) * np.sign(changed) < 0
    vs_veto = err["veto"] - err["split"]
    gain = err["LUG"] - err["direct"]
    extra = err["direct"] - err["split"]
    np.testing.assert_array_equal(forecast["veto"], np.where(reverse, base, forecast["split"]))
    masks = {"all": np.ones_like(base, bool)}
    for feature in ("gfs", "hour", "wind"):
        for i in range(4):
            mask = data[feature] == i
            masks[feature + str(i)] = mask
            if feature == "gfs":
                masks[f"gfs{i}_up"] = mask & (shift > 0)
                masks[f"gfs{i}_down"] = mask & (shift < 0)
    for name, mask in masks.items():
        stats = saved["groups"][name]
        if not mask.any():
            lib.check(stats is None, "Empty group")
            continue
        verify(stats["cells"], mask.sum())
        verify(stats["wrong"], wrong[mask].mean())
        verify(stats["wrong_kw"], (abs(shift) * wrong)[mask].mean())
        verify(stats["right_kw"], (abs(shift) * right)[mask].mean())
        verify(stats["zero_kw"], (abs(shift) * (y == base))[mask].mean())
        crossed = right & ((y - forecast["direct"]) * shift < 0)
        verify(stats["overshoot_kw"], 2 * (err["direct"] * crossed)[mask].mean())
        verify(stats["v2_kw"], gain[mask].mean())
        verify(stats["vs_v2_kw"], extra[mask].mean())
        verify(stats["vs_v3_kw"], (err["joint"] - err["split"])[mask].mean())
        verify(stats["vs_veto_kw"], vs_veto[mask].mean())
        verify(stats["flips"], reverse[mask].sum())
        verify(stats["zeros"], ((changed == 0) & (shift != 0) & mask).sum())
        verify(stats["flip_benefit_kw"], np.maximum(vs_veto[mask], 0).mean())
        verify(stats["flip_harm_kw"], np.minimum(vs_veto[mask], 0).mean())
        verify(stats["corrected"], (reverse & wrong & mask).sum())
        verify(stats["spoiled"], (reverse & right & mask).sum())
        verify(stats["still_wrong"], ((y - base) * changed < 0)[mask].mean())
        if (reverse & mask).any():
            verify(stats["flip_only_kw"], vs_veto[reverse & mask].mean())

    details = {}
    actual = np.broadcast_to(observed_wind[:, None, :], base.shape)
    for i in range(4):
        for name, mask in ((f"observed{i}", actual == i), (f"gfs{i}", data["gfs"] == i)):
            if not mask.any():
                continue
            row = dict(cells=int(mask.sum()), issues=len(np.unique(issue[mask.any((1, 2))])),
                       wrong=float(wrong[mask].mean()), share=float(mask.mean()))
            for k, values in (("v2", gain), ("vs_v2", extra), ("vs_veto", vs_veto),
                              ("vs_lug", err["LUG"] - err["split"])):
                ci = prior.grouped_ci(daily, mask, values)
                row[k] = dict(kw=float(values[mask].mean()), days7=None if ci is None else ci.tolist())
            details[name] = row
    return dict(checks=len(gaps), max_difference=max(gaps), wins=wins, days=details,
                matched_wind=float((actual < 3).mean()),
                veto_positive_identical=bool(np.array_equal(forecast["veto"], forecast["positive"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=["smoke", "dev"], required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))
    from scripts import audit_paired_gain_v2 as lib
    from scripts import audit_paired_gain_v3 as prior
    from scripts import run_latency_voi_step1 as source
    from scripts import latency_voi_step1_lib as loader

    root = args.logs / "paired_gain_v4" / args.mode
    previous = args.logs / "paired_gain_v3" / args.mode
    keys = args.logs / "X2/x2_91d4d20/a/A/keys"
    smoke = args.mode == "smoke"
    report = json.loads((root / "results.json").read_bytes())
    lib.check(report["git"] == ["25c102cb1f7208abea375bb9fd70acc4c48cdaa3", False], "Training commit")
    audit = dict(run=lib.archive(root), prior=lib.archive(previous, report["source_sha256"]),
                 script_sha256=lib.digest(Path(__file__)), farms={})
    rules = dict(replace=BASE, full=BASE + ARMS, reversal=ARMS[:2])
    rules.update({k: (k,) for k in ARMS[2:]})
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
        lib.check(meta["gain_last_label"] <= b3["issue"].min() == meta["first_B3"], "B1+B2 boundary")
        lib.check(b3["issue"].max() + 5 * lib.HOUR == meta["B3_last_label"] <= cutoff, "B3 boundary")
        with np.load(root / farm / "weights.npz") as file:
            weights = dict(file)
        with np.load(previous / farm / "B3.npz") as file:
            prior.verify_context(file, b3, inputs, rated)
            summary = rebuild(file, b3["truth"], rated, weights)
        for split in ("V1", "V2"):
            valid = lib.references(args.repo, keys, farm, split, smoke)
            with np.load(root / farm / f"{split}.npz") as file:
                outputs = dict(file)
            for k in ("issue", "turbines"):
                np.testing.assert_array_equal(outputs[k], valid[k])
            np.testing.assert_array_equal(inputs["splits"][split]["truth"], valid["truth"])
            with np.load(previous / farm / f"{split}.npz") as old:
                archived = dict(old)
            sample = inputs["splits"][split]
            old_slots = prior.verify_context(archived, sample, inputs, rated)
            measured = observed(sample, inputs)
            summary[split] = rescore(lib, prior, meta[split], archived, valid, outputs,
                                     weights, rated, measured, old_slots)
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
