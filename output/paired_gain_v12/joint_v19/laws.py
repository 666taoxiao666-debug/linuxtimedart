"""Causal conditional ensembles and fixed-margin controls, one turbine at a time."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtri
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "joint_v17"))
import paths
import risk
import audit_joint as audit

lib = audit.lib
N = paths.K
SHAPE = ("tight", "wide")
ENDS = ("product", "common")
POOL = ("v17", "v18", "matched", "recent", "sim", "gaussian")


def summarize(samples, rated):
    root = np.sqrt(abs(samples[:, :, paths.RIGHT] - samples[:, :, paths.LEFT]) / rated)
    event = risk.event(samples, rated * risk.LEVELS)
    return np.column_stack([root.mean(axis=1), event.mean(axis=1)])


def product_summary(samples, rated):
    expected = []
    for i, j in audit.PAIRS:
        values = []
        for k in range(0, len(samples), 256):
            s = samples[k:k+256]
            values.append(np.sqrt(abs(s[:, :, i, None] - s[:, None, :, j]) / rated).mean(axis=(1, 2)))
        expected.append(np.concatenate(values))
    return np.column_stack([*expected, risk.independent(samples, rated * risk.LEVELS)])


def mature_templates(times, units, points, measured, raw):
    # All rows here already have a 48-member predictive distribution.
    stats = np.column_stack([raw.mean(axis=1), raw.std(axis=1, ddof=1)])
    below = (raw < measured[:, None]).sum(axis=1)
    equal = (raw == measured[:, None]).sum(axis=1)
    z = ndtri((below + .5 * equal + .5) / (N + 1))
    corr = np.zeros((len(times), 4, 4))
    similar = np.full((len(times), N), -1, dtype=np.int32)
    for unit in np.unique(units):
        rows = np.flatnonzero(units == unit)
        rows = rows[np.argsort(times[rows])]
        ts = times[rows]
        ready = np.searchsorted(ts, ts - 5 * paths.HOUR, side="right")
        use = np.flatnonzero(ready >= N)
        if len(use) == 0:
            continue
        # Conditional Gaussian copula. Identity prior with one effective vote.
        discount = .995 ** np.arange(1, len(rows) + 1)
        votes = z[rows, :, None] * z[rows, None, :] / discount[:, None, None]
        prefix = np.cumsum(votes, axis=0)[ready[use] - 1] + np.eye(4)
        scales = np.sqrt(np.diagonal(prefix, axis1=1, axis2=2))
        corr[rows[use]] = prefix / scales[:, :, None] / scales[:, None, :]
        for start in range(0, len(use), 128):
            group = use[start:start+128]
            past = rows[:ready[group[-1]]]
            cost = cdist(stats[rows[group]], stats[past], "sqeuclidean")
            cost[ts[group, None] < times[past] + 5 * paths.HOUR] = np.inf
            similar[rows[group]] = past[cost.argsort(axis=1, kind="stable")[:, :N]]
    keep = similar[:, 0] >= 0
    ids = similar[keep]
    if not keep.any():
        raise ValueError("no comparable windows")
    assert (times[ids] + 5 * paths.HOUR <= times[keep, None]).all()
    assert (units[ids] == units[keep, None]).all()
    return keep, points[ids], corr[keep]


def gaussian(raw, corr, rated):
    lower = np.linalg.cholesky(corr)
    forecasts = []
    for i in range(4):
        u = qmc.Sobol(d=4, scramble=True, seed=2024+i).random_base2(6)[:N]
        z = ndtri(u) @ lower.transpose(0, 2, 1)
        forecasts.append(summarize(paths.reorder(raw, z), rated))
    return np.mean(forecasts, axis=0)


def deform(residual, a):
    center = residual.mean(axis=2, keepdims=True)
    return center + a * (residual - center)


def mix(start, left, right, weight):
    return start + (left - start) * weight[..., :1] + (right - start) * weight[..., 1:]


def build(ref, forecast, prob, state, rated, old_file, check_v15):
    target = ref["truth"].astype(float)
    time, units = ref["issue"], ref["turbines"]
    x = paths.features(ref["anchor"].astype(float) / rated, forecast / rated, prob, state)
    analog, recent = paths.neighbors(time, units, x)
    active = audit.eligibility(ref, analog, recent)
    with np.load(old_file) as z:
        np.testing.assert_array_equal(recent, z["last"])
        if check_v15:
            np.testing.assert_array_equal(analog, z["idx"])
    available = np.flatnonzero(active)
    error = target - forecast
    base = forecast[active, None] + error[analog[active]]
    mask, sim_ids, corr = mature_templates(time[active], units[active], available, target[active], base)
    rows = available[mask]
    raw = base[mask]
    ids = analog[rows]
    response = summarize(target[active, None, :], rated)
    original = summarize(base, rated)
    product = product_summary(base, rated)
    common = summarize(np.sort(base, axis=1), rated)
    _, w = risk.calibrate(time[active], response[:, 6:], original[:, 6:], product[:, 6:], common[:, 6:])
    arr = dict(rows=rows, analog=ids, sim_ids=sim_ids, corr=corr, y=response[mask],
               v17=original[mask], product=product[mask], common=common[mask],
               v18=mix(original[mask], product[mask], common[mask], w[mask]),
               gaussian=gaussian(raw, corr, rated))
    templates = dict(tight=deform(error[ids], .5), wide=deform(error[ids], 2.),
                     matched=target[ids], recent=error[recent[rows]], sim=target[sim_ids])
    sorted_raw = np.sort(raw, axis=1)
    for name, template in templates.items():
        samples = paths.reorder(raw, template)
        np.testing.assert_array_equal(np.sort(samples, axis=1), sorted_raw)
        arr[name] = summarize(samples, rated)
    # Only issue-time summaries, never the current observation.
    arr["context"] = np.column_stack([forecast[rows].mean(axis=1) / rated,
                                      raw.std(axis=1).mean(axis=1) / rated,
                                      prob[rows, :, 1].mean(axis=1),
                                      np.ptp(forecast[rows], axis=1) / rated])
    return arr
