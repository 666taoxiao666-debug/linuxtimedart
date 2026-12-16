"""Online drift adjustment, causal trust and adaptive path projection."""
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "joint_v22"))
import replay
import dependence as dep

HOUR = replay.HOUR
LOSS = dep.study.LOSS
PERIOD = 14 * 24 * HOUR
MATURITY = 5 * HOUR


def origin_mean(time, values, mask):
    """One vote per issue having at least one eligible turbine."""
    unique, ids = np.unique(time, return_inverse=True)
    count = np.bincount(ids[mask], minlength=len(unique))
    grouped = np.zeros((len(unique), values.shape[1]))
    np.add.at(grouped, ids[mask], values[mask])
    grouped /= np.maximum(count, 1)[:, None]
    return unique, ids, grouped, count > 0


def history(times, votes, power=1):
    """Discount only contributions whose fourth outcome has matured."""
    hours = (times - times[0]) / PERIOD
    ready = np.searchsorted(times, times-MATURITY, side="right")
    adjusted = votes * np.exp2(power*(hours + MATURITY/PERIOD))[:, None]
    cumulative = np.vstack([np.zeros(votes.shape[1]), np.cumsum(adjusted, axis=0)])
    return cumulative[ready] * np.exp2(-power*hours)[:, None]


def drift(data, target, pooled=False):
    high = data["anchor"] >= .94
    subset = np.ones_like(high) if pooled else high
    times, ids, errors, valid = origin_mean(data["time"], data["y"]-target, subset)
    totals = history(times, np.column_stack([errors, valid]))
    bias = totals[:, :-1] / (totals[:, -1:] + 12)
    return bias[ids] * high[:, None], totals[ids, -1]


def trust(data, base, proposal, discount=.5):
    """Optimize a single path mixture probability against mature returns."""
    high = data["anchor"] >= .94
    direction = proposal-base
    slope = (direction*(data["y"]-base)) @ LOSS
    curvature = direction**2 @ LOSS
    terms = np.column_stack([slope, curvature])
    times, ids, votes, _ = origin_mean(data["time"], terms, high)
    mean, norm = history(times, votes).T
    uncertainty = np.sqrt(history(times, votes[:, :1]**2, power=2)[:, 0])
    alpha = np.clip((mean - discount*uncertainty) / (.02+norm), 0., 1.)
    return np.where(high, alpha[ids], 1.)


def mix(base, alt, weight):
    assert np.isfinite(weight).all() and weight.min() >= 0 and weight.max() <= 1
    return base + (alt-base)*weight[:, None]


def rolling_target(train, test):
    """Fit at each block start using V1 and only earlier mature records."""
    def design(data):
        return dep.features(data, "distribution")

    def mass(t):
        _, ids, count = np.unique(t, return_inverse=True, return_counts=True)
        return 1. / count[ids]

    time = test["time"]
    edge = (time-time.min()) // PERIOD * PERIOD + time.min()
    x0, x1 = design(train), design(test)
    prior, current = .25 * mass(train["time"]), mass(time)
    scale = np.sqrt(LOSS)
    assert train["time"].max() + MATURITY <= time.min()
    result = np.empty_like(test["y"])
    fits = []
    for start in np.unique(edge):
        rows = edge == start
        past = time + MATURITY <= start
        age = (start - time[past] - MATURITY) / (42*24*HOUR)
        sample_weight = np.r_[prior, current[past] * np.exp2(-age)]
        x = np.vstack([x0, x1[past]])
        y = np.vstack([train["y"], test["y"][past]])
        model = ExtraTreesRegressor(n_estimators=64, max_depth=12, min_samples_leaf=96,
                                    max_features=.75, n_jobs=1, random_state=2024)
        model.fit(x, y*scale, sample_weight=sample_weight)
        result[rows] = model.predict(x1[rows])/scale
        fits.append((start, len(x), int(rows.sum())))
    return result, np.asarray(fits, dtype=np.int64)


def project(test, target, center, prior, templates):
    w = dep.projection(test, target, prior, center)
    result = dep.mixture(test, w, center)
    if templates is None:
        return result
    return dep.transport(result, target, templates)[0]


def estimate(train, test, raw, rated, old):
    high = test["anchor"] >= .94
    base, original = old["v22"], old["v24"]
    templates = dep.seams(raw, rated)
    weights = old["w22"]
    assert np.allclose(dep.mixture(test, weights), base, atol=1e-10, rtol=0.)
    zero = project(test, old["target"], "v17", weights, templates)
    np.testing.assert_allclose(zero, original, atol=1e-10, rtol=0.)
    gauss_w = dep.calibrate(train, test, center="gaussian")[0]
    sim_w = dep.calibrate(train, test, center="sim")[0]
    controls = dict(v22=base, v24=original, hard=np.where(high[:,None], base, original),
                    soft=mix(base, original, np.where(high, .5, 1.)),
                    gaussian=dep.mixture(test, gauss_w, "gaussian"),
                    sim=dep.mixture(test, sim_w, "sim"))

    correction, effective = drift(test, old["target"])
    only_vs = correction.copy()
    only_vs[:,6:] = 0
    pooled = drift(test, old["target"], pooled=True)[0]
    for tag, bias in (("v25", correction), ("vs_only", only_vs), ("pooled", pooled)):
        controls[tag] = project(test, old["target"]+bias, "v17", weights, templates)
    proposed = controls["v25"]
    alpha = trust(test, base, proposed)
    controls["v26"] = mix(base, proposed, alpha)
    controls["no_deduction"] = mix(base, proposed, trust(test, base, proposed, 0.))
    controls["no_drift"] = mix(base, original, trust(test, base, original))
    controls["half"] = mix(base, proposed, np.where(high, .5, 1.))

    target, fits = rolling_target(train, test)
    frozen = dep.predict(train, test, omit="distribution")
    moving_bias, _ = drift(test, target)
    frozen_bias, _ = drift(test, frozen)
    variants = {
        "moving": (target + moving_bias, "gaussian", gauss_w, templates),
        "fixed": (frozen + frozen_bias, "gaussian", gauss_w, templates),
        "residual": (target + moving_bias, "v17", weights, templates),
        "no_seam": (target + moving_bias, "gaussian", gauss_w, None),
    }
    records = dict(bias=correction, effective=effective, alpha=alpha,
                   target=target, adaptive_bias=moving_bias, fits=fits)
    for tag, variant in variants.items():
        proposal = project(test, *variant)
        gate = trust(test, base, proposal)
        safe = mix(base, proposal, gate)
        if tag == "moving":
            controls["adaptive"] = safe
            records["adaptive_alpha"] = gate
            controls["v27"] = .5*(controls["v26"]+safe)
        else:
            controls[tag] = .5*(controls["v26"]+safe)
    unguarded = project(test, target, "gaussian", gauss_w, templates)
    controls["unguarded"] = .5*(original + unguarded)
    for key in ("v25", "v26"):
        np.testing.assert_allclose(controls[key][~high], original[~high], atol=1e-10, rtol=0.)
    for values in controls.values():
        assert np.isfinite(values).all() and np.all(values[:, :6]>=-1e-10)
        assert values[:,6:].min()>=-1e-10 and values[:,6:].max()<=1+1e-10
        assert np.max(np.diff(values[:,6:], axis=1))<=1e-10
    return controls, records
