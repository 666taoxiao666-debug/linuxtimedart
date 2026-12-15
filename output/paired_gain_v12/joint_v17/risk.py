"""Fixed-marginal calibration of probabilities for any adjacent-hour ramp."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import tempfile
from itertools import product

import numpy as np
import paths
import audit_joint as audit

lib = audit.lib
LEVELS = np.array([.05, .10, .20])
METHODS = ("joint", "rank", "history", "strong")
OUT = "risk"
HERE = Path(__file__).resolve().parent


def independent(samples, limits):
    """Count all paths that stay strictly below the threshold."""
    count = samples.shape[1]
    result = np.empty((len(samples), len(limits)))
    for start in range(0, len(samples), 256):
        sl = slice(start, start + 256)
        y = samples[sl]
        good = np.ones((len(limits), len(y), count))
        for j in range(3):
            distance = abs(y[:, :, j, None] - y[:, None, :, j + 1])
            for k, threshold in enumerate(limits):
                good[k] = np.einsum("bi,bij->bj", good[k], distance < threshold)
        result[sl] = 1 - good.sum(axis=2).T / count**4
    return result


def event(power, limits):
    maximum = abs(np.diff(power, axis=-1)).max(axis=-1)
    return (maximum[..., None] >= limits).astype(float)


def full_history(t, units, active):
    rows = np.empty((len(t), 48), dtype=int)
    for u in np.unique(units):
        idx = np.flatnonzero(units == u)
        idx = idx[t[idx].argsort()]
        current = idx[active[idx]]
        length = np.searchsorted(t[idx], t[current] - 5 * paths.HOUR, side="right")
        positions = np.rint((length[:, None] - 1) * np.linspace(0, 1, 48)).astype(int)
        rows[current] = idx[positions]
    return rows[active]


def solve(gram, rhs):
    # Minimize w'Gw - 2b'w on a triangle: interior plus its three edges.
    u = np.linalg.solve(gram, rhs[..., None])[..., 0]
    first = np.clip(rhs[:, 0] / gram[:, 0, 0], 0, 1)
    second = np.clip(rhs[:, 1] / gram[:, 1, 1], 0, 1)
    cross = gram[:, 0, 1]
    fraction = np.clip((rhs[:, 0] - rhs[:, 1] - cross + gram[:, 1, 1]) /
                       (gram[:, 0, 0] - 2 * cross + gram[:, 1, 1]), 0, 1)
    candidates = np.stack([u, np.column_stack([first, first * 0]),
                           np.column_stack([second * 0, second]),
                           np.column_stack([fraction, 1 - fraction])], axis=1)
    loss = ((candidates @ gram - 2 * rhs[:, None]) * candidates).sum(axis=-1)
    loss[(candidates < 0).any(axis=2) | (candidates.sum(axis=2) > 1)] = np.inf
    return candidates[np.arange(len(loss)), loss.argmin(axis=1)]


def calibrate(t, truth, original, product_law, common):
    origins, ids, counts = np.unique(t, return_inverse=True, return_counts=True)
    delta = np.stack([product_law - original, common - original], axis=2)
    stack = np.concatenate([delta, (truth - original)[..., None]], axis=2)
    votes = delta.transpose(0, 2, 1) @ stack / 3
    totals = np.zeros((len(origins), 2, 3))
    np.add.at(totals, ids, votes)
    totals /= counts[:, None, None]
    # Prefix scaled at the first origin, then discounted back to each issue time.
    hours = (origins - origins.min()) / paths.HOUR
    totals *= np.exp2((hours[:, None, None] + 5) / 672)
    prefix = np.concatenate([np.zeros((1, 2, 3)), totals.cumsum(axis=0)])
    ready = np.searchsorted(hours + 5, hours, side="right")
    state = prefix[ready] * np.exp2(-hours[:, None, None] / 672)
    weights = solve(state[:, :, :2] + np.eye(2), state[:, :, 2])[ids]
    probs = original + (delta * weights[:, None, :]).sum(axis=2)
    return probs, weights


def run_delay(root, farm, d, ref, v15, strong):
    with np.load(root / f"{farm}_V2_{d}.npz") as z:
        active = audit.eligibility(ref, z["idx"], z["last"])
        idx, last = z["idx"][active], z["last"][active]
    times = ref["issue"]
    history = full_history(times, ref["turbines"], active)
    truth = ref["truth"].astype(float)
    limits = lib.FARMS[farm][1] * LEVELS
    label = event(truth[active], limits)
    err = truth - v15
    paths0 = err[idx]
    templates = dict(joint=paths0, rank=paths.reorder(paths0, err[last]),
                     history=paths.reorder(paths0, err[history]))
    forecasts = {}
    for name, values in templates.items():
        forecasts[name] = event(v15[active, None] + values, limits).mean(axis=1)
    forecasts["strong"] = event(strong[active, None] + (truth - strong)[idx], limits).mean(axis=1)
    weights = {}
    for name in METHODS:
        prefix = "strong_" if name == "strong" else ""
        if name in ("joint", "strong"):
            law = strong[active, None] + (truth - strong)[idx] if prefix else v15[active, None] + paths0
            forecasts[prefix + "product"] = independent(law, limits)
            forecasts[prefix + "common"] = event(np.sort(law, axis=1), limits).mean(axis=1)
        forecasts[name + "_cal"], weights["w_" + name] = calibrate(
            times[active], label, forecasts[name], forecasts[prefix + "product"], forecasts[prefix + "common"])
    for arr in forecasts.values():
        assert arr.min() > -1e-12 and arr.max() < 1 + 1e-12 and np.diff(arr, axis=1).max() <= 1e-12
    return dict(**forecasts, **weights)


def score(times, truth, data):
    result = {}
    for k, label in enumerate(("5", "10", "20")):
        observed = truth[:, k, None]
        losses = {n: (p[:, :, k] - observed)**2 for n, p in data.items() if not n.startswith("w_")}
        table = {}
        for key, loss in losses.items():
            table[key] = dict(brier=float(loss.mean()), bias=float(data[key][:, :, k].mean() - observed.mean()))
            for reference in ("joint", "joint_cal"):
                gap = (loss - losses[reference]).mean(axis=1)
                comparison = audit.previous.intervals(times, gap)
                comparison["quarters"] = [float(gap[np.isin(times, part)].mean())
                                          for part in np.array_split(np.unique(times), 4)]
                table[key][reference] = comparison
        result[label] = dict(rate=float(observed.mean()), table=table)
    result["mix"] = {k: v.mean(axis=(0, 1)).tolist() for k, v in data.items() if k.startswith("w_")}
    result["rows"] = len(times)
    return result


def run(logs, work, mode):
    root = logs / audit.RUN / mode
    base = logs / audit.source.RUN / mode
    lib.archive(root, audit.PINS[mode])
    lib.archive(base, audit.previous.PINS[mode])
    locks = json.loads((base / "selection.json").read_bytes())
    results = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for farm in lib.FARMS:
            ref = audit.source.reference(logs, farm, "V2", mode == "smoke")
            with np.load(base / f"{farm}_V2.npz") as z:
                for k in ("issue", "turbines"):
                    np.testing.assert_array_equal(ref[k], z[k])
                jobs = [pool.submit(run_delay, root, farm, d, ref, z["v15"][:, d],
                                    z[locks[farm]["model"]][:, d]) for d in range(5)]
            records = [task.result() for task in jobs]
            predictions = {n: np.stack([r[n] for r in records], axis=1) for n in records[0]}
            with np.load(root / f"{farm}_V2_0.npz") as z:
                mask = z["idx"][:, 0] >= 0
            t = ref["issue"][mask]
            label = event(ref["truth"][mask].astype(float), lib.FARMS[farm][1] * LEVELS)
            results[farm] = score(t, label, predictions)
            np.savez(work / f"{farm}.npz", issue=t, turbines=ref["turbines"][mask], **predictions)
            print(mode, farm, results[farm]["10"]["table"]["joint_cal"]["brier"], flush=True)
    outcomes = {}
    if mode == "dev":
        for reference, names in (("joint", ("rank", "history", "product")),
                                 ("joint_cal", ("joint", "rank_cal", "history_cal", "strong_cal"))):
            outcomes[reference] = {}
            for name in names:
                cells = {f: r["10"]["table"][name][reference] for f, r in results.items()}
                wins = [f for f, v in cells.items() if min(v["d7"][0], v["t8"][0]) > 0]
                passed = len(wins) >= 2 and all(v["mean"] > 0 for v in cells.values())
                outcomes[reference][name] = dict(wins=wins, passed=passed)
    report = dict(plan=lib.digest(HERE / "RISK_PLAN.md"), script=lib.digest(Path(__file__)),
                  pin=audit.PINS[mode], scores=results, outcomes=outcomes)
    audit.source.write(work / "results.json", report)
    audit.source.write(work / "sha256.json", {p.name: lib.digest(p) for p in sorted(work.iterdir())})
    print(mode, lib.digest(work / "sha256.json"), outcomes, flush=True)


def tests():
    rng = np.random.default_rng(123)
    samples = rng.uniform(size=(7, 4, 4))
    limits = np.array([.1, .25, .5])
    check = [event(samples[:, ids, np.arange(4)], limits) for ids in product(range(4), repeat=4)]
    audit.near(independent(samples, limits), np.mean(check, axis=0))
    t = paths.HOUR * np.repeat(np.arange(30), 2)
    y, a, b, c = rng.uniform(size=(4, len(t), 3))
    before = calibrate(t, y, a, b, c)
    y[30:] = 1.
    after = calibrate(t, y, a, b, c)
    for left, right in zip(before, after):
        np.testing.assert_array_equal(left[:40], right[:40])
    print("exact product and future perturbation passed", flush=True)


if __name__ == "__main__":
    tests()
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args()
    if args.logs:
        out = args.logs / audit.RUN / OUT
        out.mkdir(exist_ok=True)
        for mode in ("smoke", "dev"):
            dest = out / mode
            if dest.exists():
                raise FileExistsError(dest)
            with tempfile.TemporaryDirectory(dir=out, prefix=".risk-") as tmp:
                run(args.logs, Path(tmp), mode)
                Path(tmp).rename(dest)
