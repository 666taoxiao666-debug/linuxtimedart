"""Read-only bias diagnostic on immutable V1/V2 forecasts. No fitting or data writes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

WINDOWS = {"Kelmarsh": ("2021-01", "2021-07", "2022-01", 2050),
           "Penmanshiel": ("2020-01", "2020-07", "2021-01", 2050),
           "HoT": ("2023-07", "2023-10", "2024-01", 2300)}
BINS = (.05, .25, .75, .95)
NS = 3600000000000
RUNS = [
    {
        "previous": "peer_power_v1/0101bdb_r1/train",
        "previous_commit": "0101bdbd09bbf155085b6d1530bcf38037605a1c",
        "previous_completed_sha256": "e5bb3c7cfd74b696153ad1881cfc740a99f8987c54c328843010a83635f28f84"
    },
    {
        "previous": "peer_power_v2/f493ab5_r1/train",
        "previous_completed_sha256": "98882fb4113f479444bda28d2b86a206ffa1f7274b9309a6cf8c3711805a2e88",
        "previous_commit": "f493ab5ec423c41c7e1316a415bd25da911b4cd1"
    },
    {
        "previous": "peer_power_v3/a11fae6_r1/train",
        "previous_commit": "a11fae63fc1db5c12232831d4bf8951eb73f3662",
        "previous_completed_sha256": "8ef5facd06e05a6a2fa3d6a576bc53bb4bfcee432594976388034bc19ee17644"
    },
    {
        "previous": "peer_power_v4/25f99f9_r1/train",
        "previous_completed_sha256": "f2261b61c77da3b0ae508370415e31fe9d48ccd199e48e5dcf5788cec5a0a20b",
        "previous_commit": "25f99f9c5f89c8dee783a805a437d95f10d2e873"
    },
    {
        "previous": "peer_power_v5/ab825b3_r1/train",
        "previous_completed_sha256": "c4af30df52a4e902126289bb5931c397a8349720204382d324886d2cc21a170b",
        "previous_commit": "ab825b323b6d7e5a355c286bca296f379a4e74e3"
    },
    {
        "previous": "peer_power_v6/d2f0780_r1/train",
        "previous_completed_sha256": "1c850b93783874f1a7e6a6481d1b782e51ca01caa0a0ff4739e7073e1746baaf",
        "previous_commit": "d2f07800e363b12307491af1d735693bf1ec9d32"
    },
    {
        "previous": "peer_power_v10/deaf271_r1/train",
        "previous_completed_sha256": "46da4915e832a7150654000996ed5ac9fc004c89e85c1b52876391430eb012aa",
        "previous_commit": "deaf271017a14e8a198e4ed5cc474a15bb49e888"
    }
]


def check(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed file {path}")
    return path


def load(logs, farm, split, version):
    if farm not in WINDOWS or split not in ("V1", "V2") or version not in (1, 2, 3, 4, 5, 6, 10):
        raise ValueError("Only registered development cohorts")
    if split == "V1" and version != 5:
        raise ValueError("Only the v5 ensemble is used for history")
    info = RUNS[-1 if version == 10 else version - 1]
    folder = logs / info["previous"]
    receipt = check(folder / "completed.json", info["previous_completed_sha256"])
    done = json.loads(receipt.read_bytes())
    if (done["status"] != "COMPLETED" or (folder / "failed.json").exists()
            or done["identity"]["commit"] != info["previous_commit"]):
        raise ValueError("Invalid source")
    registry = json.loads(check(folder / "registry.json", done["registry_sha256"]).read_bytes())
    name = f"{farm}/" + ("time_" if version == 6 else "") + split + ".npz"
    with np.load(check(folder / name, registry[name]), allow_pickle=False) as arr:
        if not np.array_equal(arr["seeds"], [2024, 2025, 2026]) or not np.array_equal(arr["horizons"], [1, 2, 3, 4]):
            raise ValueError("Wrong axes")
        t, u = arr["issue"], arr["turbines"]
        pred = arr[{6: "dynamic", 10: "six"}.get(version, "candidate")].astype(float)
        y = None if version in (6, 10) else arr["truth"].astype(float)
    if (t.ndim != 1 or not t.size or u.shape != t.shape or (t % NS).any()
            or len(np.unique(np.stack((t, u), axis=1), axis=0)) != len(t)
            or pred.shape != (1 if version == 10 else 3, len(t), 4) or not np.isfinite(pred).all()
            or (y is not None and (y.shape != (len(t), 4) or not np.isfinite(y).all()))):
        raise ValueError("Invalid keys or data")
    start, middle, end = [int(np.datetime64(d, "h").astype(int)) for d in WINDOWS[farm][:3]]
    lo, hi = (start, middle) if split == "V1" else (middle, end)
    t = t // NS
    if t.min() < lo or t.max() + 4 > hi:
        raise ValueError("Out of range")
    return t, u, pred, y


def bands(pred, rated):
    return np.searchsorted(BINS, pred / rated, side="right")


def stable_shift(t, residual, mask, rated):
    """Pool all horizons. Two calendar-ordered halves must agree on direction."""
    first = t < np.median(np.unique(t))
    parts = [mask & flag[:, None] for flag in (first, ~first)]
    counts = [len(np.unique(t[part.any(1)])) for part in parts]
    if min(counts) < 48:
        return 0., counts
    low, high = (np.median(residual[part]) for part in parts)
    if low * high <= 0:
        return 0., counts
    return float(np.clip(.5 * np.median(residual[mask]), -.01 * rated, .01 * rated)), counts


def history(t, pred, y, boundary, rated):
    """All labels must have matured at least an hour before the V2 boundary."""
    ok = t + 5 <= boundary
    if not ok.any():
        raise ValueError("No mature rows")
    time, pred, y = t[ok], pred[ok], y[ok]
    err = y - pred
    group = bands(pred, rated)
    tab = [stable_shift(time, err, group == j, rated) for j in range(5)]
    global_shift, _ = stable_shift(time, err, np.ones_like(err, dtype=bool), rated)
    return dict(shifts=[v[0] for v in tab], counts=[v[1] for v in tab],
                constant=global_shift, latest_target=int(time.max() + 4), rows=len(time))


def correction(pred, rated, table):
    """Inference uses one forecast and frozen offsets. No labels or peer masks."""
    if not np.isfinite(pred).all() or not np.isfinite(rated) or rated <= 0:
        raise ValueError("Invalid forecast")
    shifts = np.asarray(table["shifts"])
    if shifts.shape != (5,) or not np.isfinite(shifts).all() or (abs(shifts) > .01 * rated).any():
        raise ValueError("Invalid correction table")
    return shifts[bands(pred, rated)]


def recent(t, y, pred):
    """Exact six-hour lag only. Ignore previous issues with fewer than three units."""
    ids, ix, counts = np.unique(t, return_inverse=True, return_counts=True)
    order = np.argsort(ix.reshape(-1))
    e = y - pred
    portions = np.split(order, np.cumsum(counts)[:-1])
    cache = {int(h) + 6: np.median(e[rows, 3]) for h, rows in zip(ids, portions) if len(rows) >= 3}
    lag = np.array([cache.get(int(h), np.nan) for h in t])
    valid = np.isfinite(lag)
    return dict(coverage=float(valid.mean()),
                agreement=(lag[valid, None] * e[valid] > 0).mean(0).tolist() if valid.any() else None)


def shared_weight(previous, truth):
    """Match original v7 definition, then average over the three paired paths."""
    if previous.shape != (6, 3, len(truth), 4):
        raise ValueError("Incorrect number of paths")
    return ((previous.min(0) > truth) | (previous.max(0) < truth)).mean(0)


def paired(delta, t, weights):
    ids, ix = np.unique(t, return_inverse=True)
    num = np.bincount(ix.reshape(-1), weights=(delta * weights).sum(1))
    den = np.bincount(ix.reshape(-1), weights=weights.sum(1))
    n = len(ids)
    starts = np.random.default_rng(2024).integers(0, n - 7, size=(2000, (n + 7) // 8))
    blocks = (starts[:, :, None] + np.arange(8)).reshape(2000, -1)[:, :n]
    ci = np.quantile(num[blocks].sum(1) / den[blocks].sum(1), [.025, .975])
    return dict(gain=float(num.sum() / den.sum()), ci=ci.tolist())


def replay(logs, farm):
    _, middle, _, rated = WINDOWS[farm]
    t1, _, pred1, y1 = load(logs, farm, "V1", 5)
    table = history(t1, pred1.mean(0), y1, int(np.datetime64(middle, "h").astype(int)), rated)
    t, u, pred, _ = load(logs, farm, "V2", 10)
    if table["latest_target"] + 1 > t.min():
        raise ValueError("Overlapping correction data")
    baseline = pred[0]
    shift = correction(baseline, rated, table)
    corrected = baseline + shift
    # V2 labels and historical disagreements enter only the diagnostic below.
    previous = []
    truth = None
    for version in range(1, 7):
        time, unit, x, y = load(logs, farm, "V2", version)
        if not np.array_equal(time, t) or not np.array_equal(unit, u):
            raise ValueError("Different cohort")
        if version == 1:
            truth = y
        elif version != 6 and not np.array_equal(truth, y):
            raise ValueError("Historical labels do not match")
        previous.append(x)
    np.testing.assert_allclose(previous[4].mean(0), baseline, atol=1e-9, rtol=0)
    shared = shared_weight(np.stack(previous), truth)
    orig = abs(baseline - truth)
    after = abs(corrected - truth)
    delta = orig - after
    plain = abs(baseline + table["constant"] - truth)
    all_rows = np.ones_like(delta)
    h4 = orig[:, -1] >= .3 * rated
    if not h4.any():
        raise ValueError("No large errors")
    return dict(rows=len(t), issues=len(np.unique(t)), v1=table,
                old_mae=float(orig.mean()), adjusted_mae=float(after.mean()),
                old_rmse=float(np.sqrt(np.square(orig).mean())),
                adjusted_rmse=float(np.sqrt(np.square(after).mean())),
                changed=float((shift != 0).mean()), same_share=float(shared.mean()),
                old_same_mae=float(np.average(orig, weights=shared)),
                adjusted_same_mae=float(np.average(after, weights=shared)),
                same=paired(delta, t, shared), other=paired(delta, t, 1 - shared),
                overall=paired(delta, t, all_rows), vs_constant=paired(plain - after, t, all_rows),
                lead_gain=delta.mean(0).tolist(), large_h4_n=int(h4.sum()),
                large_h4_gain=float(delta[h4, -1].mean()),
                lag6=recent(t, truth, baseline),
                old_high=float((np.stack(previous).min(0) > truth).mean()),
                old_low=float((np.stack(previous).max(0)<truth).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    args = parser.parse_args()
    results = {farm: replay(args.logs, farm) for farm in WINDOWS}
    ok = all(results[farm][k]["ci"][0] > 0 for farm in ("Kelmarsh", "Penmanshiel")
             for k in ("overall", "same", "vs_constant"))
    print(json.dumps(dict(farms=results, development_only=True, supported=bool(ok)), allow_nan=False))


if __name__ == "__main__":
    main()
