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


def load(logs, farm, split, version, *, forecast_only=False):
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
        y = None if forecast_only or version in (6, 10) else arr["truth"].astype(float)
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


def spread_gate(hist_t, paths, current_paths, rated, boundary):
    """Low spread relative to V1 within each predicted power bin and lead."""
    if (paths.shape != (3, len(hist_t), 4) or current_paths.ndim != 3
            or current_paths.shape[0] != 3 or current_paths.shape[2] != 4
            or not np.isfinite(paths).all() or not np.isfinite(current_paths).all()):
        raise ValueError("Expected the three paired paths")
    keep = hist_t + 5 <= boundary
    bins = bands(paths.mean(0), rated)
    current = bands(current_paths.mean(0), rated)
    hist_span = np.ptp(paths, axis=0)
    span = np.ptp(current_paths, axis=0)
    active = np.zeros_like(span, dtype=bool)
    for h in range(4):
        for k in range(5):
            sel = keep & (bins[:, h] == k)
            if len(np.unique(hist_t[sel])) >= 48:
                limit = np.median(hist_span[sel, h])
                active[:, h] |= (current[:, h] == k) & (span[:, h] <= limit)
    return active


def describe_gate(t, shared, delta, mask, shift, orig, corrected, plain):
    active = mask & (shift != 0)
    benefit = delta * active
    after = np.where(active, corrected, orig)
    return dict(changed=float(active.mean()), active_shared=float(shared[active].mean()) if active.any() else None,
                adjusted_mae=float(np.mean(after)), adjusted_rmse=float(np.sqrt(np.mean(after**2))),
                same=paired(benefit, t, shared), other=paired(benefit, t, 1 - shared),
                overall=paired(benefit, t, np.ones_like(delta)),
                vs_constant=paired(plain - after, t, np.ones_like(delta)),
                vs_ungated=paired(benefit - delta, t, np.ones_like(delta)))


def rolling(t, pred, truth, rated):
    """Forward replay: keep only completed issues from the last 28 days. V2 cold start."""
    if (t.ndim != 1 or pred.shape != (len(t), 4) or truth.shape != pred.shape
            or not np.isfinite(pred).all() or rated <= 0):
        raise ValueError("Unexpected rolling data")
    ids, inv, n = np.unique(t, return_inverse=True, return_counts=True)
    order = np.argsort(inv.reshape(-1), kind="stable")
    edges = np.r_[0, np.cumsum(n)]
    group = bands(pred, rated)
    shift = np.zeros_like(pred, dtype=float)
    plain = shift.copy()
    max_mature = np.full(len(ids), -1, dtype=np.int64)
    for i, now in enumerate(ids):
        left, mid, right = np.searchsorted(ids, [now - 28*24, now - 14*24, now - 4])
        if mid - left < 24 or right - mid < 24:
            continue
        past = order[edges[left]:edges[right]]
        cur = order[edges[i]:edges[i+1]]
        if t[past].max() + 5 > now or not np.isfinite(truth[past]).all():
            raise ValueError("Unmatured or invalid historical observation")
        max_mature[i] = t[past].max() + 4
        errors = truth[past] - pred[past]
        prev = group[past]
        early = t[past] < now - 14*24
        for k in (-1, *np.unique(group[cur])):
            keep = np.ones(errors.shape, dtype=bool) if k == -1 else prev == k
            first, second = keep & early[:, None], keep & ~early[:, None]
            if any(len(np.unique(t[past][sel.any(1)])) < 24 for sel in (first, second)):
                continue
            if np.median(errors[first]) * np.median(errors[second]) <= 0:
                continue
            offset = np.clip(.5 * np.median(errors[keep]), -.01 * rated, .01 * rated)
            if k == -1:
                plain[cur] = offset
            else:
                shift[cur] = np.where(group[cur] == k, offset, shift[cur])
    return shift, plain, max_mature


def allow_recent(t, truth, raw, shadow):
    """Enable the shadow correction only after a positive mean gain on mature UTC days."""
    if (t.ndim != 1 or truth.shape != (len(t), 4) or raw.shape != truth.shape
            or shadow.shape != raw.shape):
        raise ValueError("Invalid replay shape")
    # Daily decisions at 00 UTC. The last issue of the preceding day
    # may still have targets pending, so skip that entire day.
    days = t // 24
    active = np.zeros(len(t), dtype=bool)
    for day in np.unique(days):
        previous = (days >= day - 29) & (days <= day - 2)
        if not previous.any():
            continue
        if (t[previous] + 5 > day * 24).any():
            raise ValueError("Unmatured daily comparison")
        residual = truth[previous] - raw[previous]
        gain = (abs(residual) - abs(residual - shadow[previous])).mean(1)
        observed_days, ix = np.unique(days[previous], return_inverse=True)
        if len(observed_days) < 14 or not np.isfinite(gain).all():
            continue
        ix = ix.reshape(-1)
        daily = np.bincount(ix, weights=gain) / np.bincount(ix)
        active[days == day] = daily.mean() > 0
    return active


def protected_summary(t, truth, raw, shift, shared, large):
    gate = allow_recent(t, truth, raw, shift)
    active = np.where(gate[:, None], shift, 0.)
    after = abs(raw + active - truth)
    gain = abs(raw - truth) - after
    full = np.ones_like(gain)
    return dict(active_issues=int(len(np.unique(t[gate]))), changed=float((active != 0).mean()),
                adjusted_mae=float(after.mean()), adjusted_rmse=float(np.sqrt(np.mean(after**2))),
                same=paired(gain, t, shared), other=paired(gain, t, 1 - shared),
                overall=paired(gain, t, full), vs_rolling=paired(abs(raw + shift - truth) - after, t, full),
                lead_gain=gain.mean(0).tolist(), large_h4_gain=float(gain[large, -1].mean()))


def rolling_summary(t, truth, baseline, shared, rated, orig, static_loss, large):
    shift, plain, last = rolling(t, baseline, truth, rated)
    use = last != -1
    if not use.any():
        raise ValueError("No mature context")
    changed = baseline + shift
    loss = abs(changed - truth)
    delta = orig - loss
    constant = abs(baseline + plain - truth)
    ones = np.ones_like(loss)
    return dict(protected=protected_summary(t, truth, baseline, shift, shared, large),
                changed=float((shift != 0).mean()), min_gap_h=int((np.unique(t)[use] - last[use]).min()),
                eligible_issues=int(use.sum()), adjusted_mae=float(loss.mean()),
                adjusted_rmse=float(np.sqrt(np.mean(loss**2))),
                same=paired(delta, t, shared), other=paired(delta, t, 1 - shared),
                overall=paired(delta, t, ones), vs_constant=paired(constant - loss, t, ones),
                vs_static=paired(static_loss - loss, t, ones),
                lead_gain=delta.mean(0).tolist(), large_h4_gain=float(delta[large, -1].mean()))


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
    t5, u5, paths, _ = load(logs, farm, "V2", 5, forecast_only=True)
    if not np.array_equal(t, t5) or not np.array_equal(u, u5):
        raise ValueError("Mismatched spread cohort")
    np.testing.assert_allclose(paths.mean(0), baseline, atol=1e-9, rtol=0)
    mask = spread_gate(t1, pred1, paths, rated, int(np.datetime64(middle, "h").astype(int)))
    # V2 labels enter only the evaluation below.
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
                rolling=rolling_summary(t, truth, baseline, shared, rated, orig, after, h4),
                low_spread=describe_gate(t, shared, delta, mask, shift, orig, after, plain),
                old_high=float((np.stack(previous).min(0) > truth).mean()),
                old_low=float((np.stack(previous).max(0)<truth).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    args = parser.parse_args()
    results = {farm: replay(args.logs, farm) for farm in WINDOWS}
    ok = all(results[farm][k]["ci"][0] > 0 for farm in ("Kelmarsh", "Penmanshiel")
             for k in ("overall", "same", "vs_constant"))
    rolling_ok = all(results[farm]["rolling"][k]["ci"][0] > 0 for farm in ("Kelmarsh", "Penmanshiel")
                     for k in ("overall", "same", "vs_constant"))
    print(json.dumps(dict(farms=results, development_only=True, supported=bool(ok),
                          rolling_supported=bool(rolling_ok)), allow_nan=False))


if __name__ == "__main__":
    main()
