"""Score the seven frozen Step 2b arms. The CLI accepts explicit farm-year packet names."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


BACKBONES = ["LightGBM", "TSMixer"]
ARMS = ["full", "pool", "LG", "LUG", "parent", "old_LG", "old_LUG"]
METRICS = ["normalized_IS", "hit", "normalized_width", "IS_kW", "width_kW"]
YEARS = {"Kelmarsh": [2022], "Penmanshiel": [2021], "HoT": [2024, 2025]}
HOUR = 3_600_000_000_000


def load_packet(path, start, end):
    with np.load(path, allow_pickle=False) as z:
        issue, count, sums = (z[name] for name in ("issue", "count", "sums"))
        for name, expected in (("backbones", BACKBONES), ("arms", ARMS), ("metrics", METRICS)):
            if z[name].tolist() != expected:
                raise ValueError(f"{path}: unexpected {name}")
    first, stop = (int(np.datetime64(d, "ns").astype(np.int64)) for d in (start, end))
    expected_issue = np.arange(first, stop - 3 * HOUR, HOUR, dtype=np.int64)
    if not np.array_equal(issue, expected_issue) or count.shape != (len(issue), 4):
        raise ValueError(f"{path}: incorrect UTC grid or horizon count")
    if count.dtype.kind not in "iu" or not np.isin(count, [0, 15]).all():
        raise ValueError(f"{path}: incomplete seed/delay support")
    if sums.shape != (*count.shape, 2, 7, 5) or not np.isfinite(sums).all():
        raise ValueError(f"{path}: invalid metric array")
    if (sums < 0).any() or (sums[count == 0] != 0).any() or (sums[..., 1] > count[..., None, None] + 1e-8).any():
        raise ValueError(f"{path}: invalid metric sum or hits")
    # Each available horizon contains 15 cases. This same constant cancels in every mean.
    return issue, count.sum(axis=1), sums[..., :2].sum(axis=1)


def draws(packet, day, rng):
    issue, count, sums = packet
    if day:
        index = (issue - issue[0]) // (24 * HOUR)
        daily_count = np.zeros(1 + index[-1], dtype=np.int64)
        daily_sums = np.zeros((len(daily_count), *sums.shape[1:]))
        np.add.at(daily_count, index, count)
        np.add.at(daily_sums, index, sums)
        count, sums = daily_count, daily_sums
        block, minimum = 7, 35
    else:
        keep = count > 0
        count, sums = count[keep], sums[keep]
        block, minimum = 8, 40
    n = len(count)
    out = np.full((2000, *sums.shape[1:]), np.nan)
    if np.count_nonzero(count) < minimum:
        return out
    def prefix(arr):
        return np.concatenate([np.zeros_like(arr[:1]), np.cumsum(np.concatenate([arr, arr[:block]]), axis=0)])
    num, den = prefix(sums), prefix(count)
    whole, tail = divmod(n, block)
    for offset in range(0, len(out), 32):
        size = min(32, len(out) - offset)
        start = rng.integers(n, size=(size, whole + bool(tail)))
        ix = start[:, :whole]
        total = (num[ix + block] - num[ix]).sum(axis=1)
        weight = (den[ix + block] - den[ix]).sum(axis=1)
        if tail:
            ix = start[:, -1]
            total += num[ix + tail] - num[ix]
            weight += den[ix + tail] - den[ix]
        np.divide(total, weight[:, None, None, None], out=out[offset:offset + size],
                  where=weight[:, None, None, None] > 0)
    return out


def summarize(packets):
    """Chronologically ordered years, weighted equally regardless of observed sample counts."""
    sizes = [int(c.sum() // 15) for _, c, _ in packets]
    if not all(sizes):
        return dict(status="INSUFFICIENT", scored=sizes)
    means = np.mean([s.sum(axis=0) / c.sum() for _, c, s in packets], axis=0)
    gain = means[:, 1:, 0] - means[:, :1, 0]
    error = np.abs(means[..., 1] - 0.90)
    guard = error[:, :1] <= np.maximum(error[:, 1:], 0.015) + 1e-8
    out = dict(scored=sizes, means=means.tolist(), gain=gain.tolist(), coverage_ok=guard.tolist())
    for name, day in (("days7", True), ("issues8", False)):
        # Each year uses its own chronological sampling frame and RNG stream.
        rng = np.random.default_rng(2024)
        joint = np.mean([draws(packet, day, rng) for packet in packets], axis=0)
        joint = joint[np.isfinite(joint).all(axis=(1, 2, 3))]
        gain_draws = joint[:, :, 1:, 0] - joint[:, :, :1, 0]
        bounds = np.quantile(gain_draws, [0.025, 0.975], axis=0).tolist() if len(joint) else None
        out[name] = dict(draws=len(joint), gain_ci=bounds)
    primary = out["days7"]
    if not guard[:, :2].all():
        status = "NEGATIVE"
    elif primary["draws"] < 1950:
        status = "INSUFFICIENT"
    else:
        status = "PASS" if (np.array(primary["gain_ci"])[0, :, :2] > 0).all() else "NEGATIVE"
    return dict(status=status, **out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-root", type=Path, required=True)
    cases = [f"{farm}_{year}" for farm, years in YEARS.items() for year in years]
    parser.add_argument("--case", action="append", choices=cases, required=True)
    args = parser.parse_args()
    if len(set(args.case)) != len(args.case):
        parser.error("Duplicate farm-year")
    report = dict(backbones=BACKBONES, arms=ARMS, means_metrics=METRICS[:2], contrasts=ARMS[1:],
                  sha256={}, years={}, farms={})
    for farm, years in YEARS.items():
        packets = []
        for year in years:
            key = f"{farm}_{year}"
            if key in args.case:
                path = args.packet_root / key / "paired.npz"
                if not path.exists():
                    report["years"][key] = dict(status="INSUFFICIENT", missing=str(path))
                    continue
                report["sha256"][key] = hashlib.sha256(path.read_bytes()).hexdigest()
                packet = load_packet(path, f"{year}-01-01", f"{year + 1}-01-01")
                packets.append(packet)
                report["years"][key] = summarize([packet])
        if len(packets) < len(years):
            status = dict(status="INSUFFICIENT")
        elif len(years) == 1:
            status = report["years"][f"{farm}_{years[0]}"]
        else:
            status = summarize(packets)
        report["farms"][farm] = status
    states = [item["status"] for item in report["farms"].values()]
    report["gate"] = ("PASS" if states.count("PASS") >= 2 else
                      "NEGATIVE" if states.count("NEGATIVE") >= 2 else "INSUFFICIENT")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
