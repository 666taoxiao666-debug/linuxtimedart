"""Independent score, attribution, and conditional-weight reconstruction from development data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = ("LUG", "direct", "solo", "tree")
EXTRA = ("pooled_context", "state", "weather", "horizon", "marginal", "raw", "naive")
ABLATIONS = ("level", "paths", "no_hour", "no_weather", "no_state")
GRID = np.linspace(0, 2, 17)


def verify_context(data, sample, farm, rated):
    def code(x, limits):
        return np.where(np.isfinite(x), np.searchsorted(limits, x, side="right"), 3)

    for field in ("issue", "turbines"):
        np.testing.assert_array_equal(data[field], sample[field])
    rows = farm["rows"][sample["idx"][:, -1]]
    power = rows[:, 20]
    np.testing.assert_array_equal(data["wind"], np.broadcast_to(
        code(rows[:, 9], [-1.5, 1.5])[:, None, None], data["wind"].shape))
    for k, x, bounds in [("load", power / rated, [.1, .9]),
                         ("motion", (rows[:, 6] - power) / rated, [-.05, .05])]:
        np.testing.assert_array_equal(data[k], np.broadcast_to(code(x, bounds)[:, None, None], data[k].shape))
    t = sample["hidx"][:, -1]
    for j, tag in enumerate(("d6", "d9", "d12", "d15", "d18")):
        tab = farm["tables"][farm["vix"][tag]]
        change = tab["current"][t, 6:10].astype("f4") - tab["hist"][t, None].astype("f4")
        active = tab["masks"][t, 6:10] > 0
        np.testing.assert_array_equal(data["gfs"][:, j], np.where(active, code(change, [-1, 1]), 3))
    np.testing.assert_array_equal(data["hour"], np.broadcast_to(np.arange(4), data["hour"].shape))
    return np.ravel_multi_index(tuple(data[k] for k in ("hour", "wind", "gfs", "load", "motion")), (4,) * 5)


def verify_weights(b3, slots, truth, table):
    """Sort observations by cell and origin. Reconstruct every occupied joint and its parents."""
    cells = slots.flatten()
    starts = np.repeat(b3["issue"], 20)
    anchor = b3["LUG"].astype(float)
    end = b3["direct"].astype(float)
    shift = (end - anchor).flatten()
    error = (truth[:, None, :] - end).flatten()
    order = np.lexsort((starts, cells))
    starts, cells, shift, error = (x[order] for x in (starts, cells, shift, error))
    levels = {}
    for name, keys, size in (("root", np.zeros_like(cells), 1), ("hour", cells // 256, 4),
                             ("wind", cells // 16, 64), ("state", cells // 256 * 16 + cells % 16, 64),
                             ("joint", cells, 1024)):
        # Keep timestamps intact when combining adjacent fine cells.
        rank = np.lexsort((starts, keys))
        group, stamp = keys[rank], starts[rank]
        first = np.flatnonzero(np.r_[True, (np.diff(group) != 0) | (np.diff(stamp) != 0)])
        by_time = np.add.reduceat(np.abs(shift[rank]), first)
        observed = group[first]
        totals = np.bincount(observed, by_time, minlength=size)
        squares = np.bincount(observed, by_time * by_time, minlength=size)
        eff = np.divide(totals ** 2, squares, out=np.zeros(size), where=squares != 0)
        raw = np.zeros((size, 17))
        edges = np.flatnonzero(np.r_[True, np.diff(group) != 0])
        for j in range(17):
            diff = abs(error + (1 - GRID[j]) * shift) - abs(error)
            raw[group[edges], j] = np.add.reduceat(diff[rank], edges)
        levels[name] = (raw / np.where(totals > 0, totals, 1.)[:, None], eff)

    def shrink(name, parent):
        losses, n = levels[name]
        return (n[:, None] * losses + 128 * parent) / (n[:, None] + 128)

    root = shrink("root", (1 - GRID) ** 2 / 10)
    time = shrink("hour", root)
    weather = shrink("wind", np.repeat(time, 16, axis=0)).reshape(4, 16, 1, 17)
    state = shrink("state", np.repeat(time, 16, axis=0)).reshape(4, 1, 16, 17)
    final = shrink("joint", ((weather + state) * .5).reshape(1024, 17))
    np.testing.assert_allclose(levels["joint"][1], table["support"], atol=1e-8, rtol=1e-10)
    chosen = (table["joint"] * 8).astype(int)
    regret = final[np.arange(len(final)), chosen] - final.min(axis=1)
    np.testing.assert_allclose(regret, 0., atol=1e-10)
    return dict(max_regret=float(regret.max()), occupied=int(np.count_nonzero(table["support"])),
                origins=len(np.unique(starts)))


def grouped_ci(day, mask, delta):
    count = mask.sum(axis=(1, 2))
    amount = (delta * mask).sum(axis=(1, 2))
    n = int(day.max()) + 1
    if n < 14:
        return None
    totals = np.stack([np.bincount(day, amount), np.bincount(day, count)])
    table = np.pad(np.tile(totals, 2).cumsum(axis=1), ((0, 0), (1, 0)))
    rng = np.random.default_rng(2024)
    full, rem = divmod(n, 7)
    starts = rng.integers(n, size=(2000, full))
    sums = (table[:, starts + 7] - table[:, starts]).sum(axis=2)
    if rem:
        idx = rng.integers(n, size=2000)
        sums += table[:, idx + rem] - table[:, idx]
    valid = sums[1] > 0
    if valid.sum() < 1950:
        return None
    return np.percentile(sums[0, valid] / sums[1, valid], [2.5, 97.5])


def diagnostics(data, truth, rated, errors):
    original = data["LUG"].astype(float)
    c = data["direct"] - original
    e = truth[:, None, :] - original
    same = e * c > 0
    signed = np.where(same, abs(c), -abs(c))
    overshoot = np.where(same, np.maximum(0, abs(c) - abs(e)) * 2, 0)
    gain = errors["LUG"] - errors["direct"]
    extra = errors["direct"] - errors["joint"]
    np.testing.assert_allclose(signed - overshoot, gain, atol=1e-10)
    by_hour = {k: v.mean((0, 1)).tolist() for k, v in
               dict(right=same, abs_shift=abs(c), signed=signed, overshoot=overshoot).items()}
    load = np.digitize(original / rated, [.1, .9])
    bins = []
    for j in range(3):
        mask = load == j
        if not mask.any():
            bins.append(None)
            continue
        bins.append(dict(share=float(mask.mean()), median_before=float(np.median(e[mask])),
                         median_after=float(np.median((e - c)[mask])),
                         level_gain=float((errors["LUG"] - errors["level"])[mask].mean()),
                         gain=float(gain[mask].mean())))
    bands = {}
    for k, mask in (("smaller", abs(data["joint"] - original) < abs(c)),
                    ("larger", abs(data["joint"] - original) > abs(c))):
        bands[k] = dict(fraction=float(mask.mean()), net_kw=float(extra[mask].sum() / mask.size))
    return dict(direction=by_hour, predicted_power=bins, scaling=bands)



def paired_hours(lib, data, truth, errors, day):
    """Post hoc: same origin, turbine and delay across all four target hours."""
    gain = errors["LUG"] - errors["direct"]
    late = gain[:, :, 1:].mean(axis=2)
    contrast = late - gain[:, :, 0]
    residual = truth[:, None, :] - data["LUG"].astype(float)
    shift = data["direct"] - data["LUG"]
    correct = residual * shift > 0
    gross = np.where(correct, abs(shift), -abs(shift))
    cost = gross - gain
    result = dict(kw=float(contrast.mean()), days7=None,
                  gross_late=float(gross[:, :, 1:].mean()), cost_late=float(cost[:, :, 1:].mean()),
                  no_hour_max_change=float(abs(data["no_hour"] - data["direct"]).max()),
                  load_contributions=[float(gain[data["load"] == j].sum() / gain.size) for j in range(3)])
    ci = lib.intervals(day, 7, contrast.mean(axis=1))
    if ci is not None:
        result["days7"] = ci.tolist()
    for label, mask in (("all_visible", (data["gfs"] < 3).all(axis=2)),
                        ("all_missing", (data["gfs"] == 3).all(axis=2))):
        if mask.any():
            interval = grouped_ci(day, mask[:, :, None], contrast[:, :, None])
            result[label] = dict(cells=int(mask.sum()), kw=float(contrast[mask].mean()),
                                 days7=None if interval is None else interval.tolist())
    return result


def rescore(lib, data, valid, slots, weights, ref, rated):
    truth = valid["truth"].astype(float)
    issue = valid["issue"]
    day = issue // (24 * lib.HOUR)
    day -= day.min()
    indices = np.searchsorted(np.unique(issue), issue)
    errors, gaps = {}, []

    def compare(a, b):
        if a is None or b is None:
            lib.check(a is b, "Inconsistent available intervals")
        else:
            gaps.append(float(np.max(np.abs(np.asarray(a) - b))))
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)

    for k in ("joint", *EXTRA):
        pred = data["LUG"].astype(float)
        reconstructed = pred + weights[k][slots] * (data["direct"] - pred)
        np.testing.assert_array_equal(data[k], reconstructed)
    for k in ("joint", *BASE, *EXTRA, *ABLATIONS):
        err = abs(data[k].astype(float) - truth[:, None, :])
        errors[k] = err
        metrics = ref["scores"][k]
        compare(metrics["mae_kw"], err.sum() / err.size)
        compare(metrics["by_hour"], [err[:, :, h].mean() for h in range(4)])
        compare(metrics["by_delay"], [err[:, j].mean() for j in range(5)])

    wins = []
    for key, target, arms in (("attribution", "direct", ("LUG", *ABLATIONS)),
                              ("contrasts", "joint", BASE + EXTRA)):
        for k in arms:
            delta = (errors[k] - errors[target]).reshape(len(issue), -1).mean(axis=1)
            stat = ref[key][k]
            ci = lib.intervals(day, 7, delta)
            compare(stat["days7"], ci)
            compare(stat["issues8"], lib.intervals(indices, 8, delta))
            compare(stat["mean_kw"], delta.mean())
            if key == "contrasts" and ci is not None and ci[0] > 0:
                wins.append(k)

    joint = weights["joint"][slots]
    compare(ref["weight_histogram"], np.histogram(joint, bins=np.arange(-.5, 17) / 8)[0])
    compare(ref["low_support"], np.mean(weights["support"][slots] < 128))
    compare(ref["unseen"], np.mean(weights["support"][slots] == 0))
    for name, group in ref["breakdown"].items():
        for j, cell in enumerate(group):
            mask = data[name] == j
            if not mask.any():
                lib.check(cell is None, "Nonempty absent cell")
                continue
            compare(cell["fraction"], mask.mean())
            compare(cell["cells"], mask.sum())
            compare(cell["issues"], len(np.unique(issue[mask.any(axis=(1, 2))])))
            compare(cell["weight"], joint[mask].mean())
            correction = data["direct"][mask] - data["LUG"][mask]
            compare(cell["correction_kw"], correction.mean())
            compare(cell["abs_correction_kw"], abs(correction).mean())
            for label, first, second in (("v2", "LUG", "direct"), ("v3", "direct", "joint")):
                diff = errors[first] - errors[second]
                compare(cell[label + "_kw"], diff[mask].mean())
                compare(cell[label + "_days7"], grouped_ci(day, mask, diff))
    return dict(max_difference=max(gaps), checks=len(gaps), wins=wins,
                paired_hours=paired_hours(lib, data, truth, errors, day),
                diagnostics=diagnostics(data, truth, rated, errors))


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

    root = args.logs / "paired_gain_v3" / args.mode
    previous = args.logs / "paired_gain_v2" / args.mode
    keys = args.logs / "X2/x2_91d4d20/a/A/keys"
    smoke = args.mode == "smoke"
    report = json.loads((root / "results.json").read_bytes())
    lib.check(report["git"] == ["1946f0bf09ff8b6cc7fee7277f96711c3ed925fb", False], "Training commit")
    audit = dict(run=lib.archive(root), prior=lib.archive(previous, report["source_sha256"]),
                 script_sha256=lib.digest(Path(__file__)), farms={})
    rules = dict(replace=BASE, full=BASE + EXTRA)
    rules.update({k: (k,) for k in EXTRA})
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
        with np.load(root / farm / "B3.npz") as file:
            slots = verify_context(file, b3, inputs, rated)
            summary = verify_weights(file, slots, b3["truth"], weights)
        for split in ("V1", "V2"):
            valid = lib.references(args.repo, keys, farm, split, smoke)
            with np.load(root / farm / f"{split}.npz") as file:
                outputs = dict(file)
            for k in ("issue", "turbines"):
                np.testing.assert_array_equal(outputs[k], valid[k])
            np.testing.assert_array_equal(inputs["splits"][split]["truth"], valid["truth"])
            with np.load(previous / farm / f"{split}.npz") as old:
                for k in ("LUG", "direct", "solo"):
                    np.testing.assert_array_equal(outputs[k], old[k])
            slots = verify_context(outputs, inputs["splits"][split], inputs, rated)
            summary[split] = rescore(lib, outputs, valid, slots, weights, meta[split], rated)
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
