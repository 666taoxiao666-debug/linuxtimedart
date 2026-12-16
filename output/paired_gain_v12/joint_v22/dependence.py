"""Four-horizon, fixed-marginal path distributions and conditional decisions."""
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "joint_v19"))
import conditional
import verify
from conditional import online, study, risk, laws, paths, lib

PENALTY = .003
WHOLE = ("v17", "product", "common", "tight", "wide", "gaussian")
CENTERS = ("v17", "sim", "gaussian")


def membership(data, rule):
    predicted = conditional.membership(data)
    if rule == "forecast":
        return predicted
    power = data["anchor"]
    low = np.clip((.06 - power) / .05, 0, 1)
    high = np.clip((power - .94) / .05, 0, 1)
    current = np.column_stack([low, 1-low-high, high])
    if rule == "anchor":
        return current
    return (current[:, :, None] * predicted[:, None, :]).reshape(len(power), 9)


def calibrate(train, test, center="v17", pair=laws.ENDS, rule="joint"):
    def by_time(data):
        votes = study.row_votes(dict(data, v17=data[center]), pair)
        kernels = membership(data, rule)
        return study.origin_stats(data["time"], kernels[:, :, None, None] * votes[:, None])
    features = membership(test, rule)
    prior = by_time(train)[2].sum(axis=0)
    initial = conditional.solve(np.einsum("nk,kij->nij", features, prior))
    origins, rows, terms = by_time(test)
    past = online.history(origins, terms)
    online_terms = np.einsum("nk,nkij->nij", features, past[rows])
    return conditional.solve(online_terms, initial), initial


def mixture(data, weights, center="v17", pair=laws.ENDS):
    assert np.isfinite(weights).all() and weights.min() >= -1e-12
    assert weights.sum(axis=1).max() <= 1+1e-12
    return laws.mix(data[center], data[pair[0]], data[pair[1]], weights)


def features(data, omit):
    groups = {
        "power": data["forecast"],
        "state": np.column_stack([data["anchor"], data["state"] == 1, data["state"] == 2]),
        "weather": data["weather"].reshape(len(data["time"]), -1),
        "distribution": np.column_stack([data["spread"], data["v17"], data["product"], data["common"]]),
    }
    return np.column_stack([v for k, v in groups.items() if k != omit])


def projection(data, target, prior, center="v17"):
    base = data[center]
    directions = np.stack([data[k] - base for k in laws.ENDS], axis=2)
    weighted = directions.transpose(0, 2, 1) * study.LOSS
    gram = weighted @ directions + PENALTY * np.eye(2)
    rhs = np.einsum("nij,nj->ni", weighted, target-base) + PENALTY * prior
    return risk.solve(gram, rhs)


def predict(train, test, omit=None, direct=False):
    # Direct labels use only the realized, mature training rows.
    target = train["y"] * np.sqrt(study.LOSS)
    if direct:
        target = projection(train, train["y"], 0.)
    _, ids, sizes = np.unique(train["time"], return_inverse=True, return_counts=True)
    model = ExtraTreesRegressor(n_estimators=64, min_samples_leaf=96, max_depth=12,
                                max_features=.75, random_state=2024, n_jobs=1)
    model.fit(features(train, omit), target, sample_weight=1. / sizes[ids])
    result = model.predict(features(test, omit))
    return result if direct else result / np.sqrt(study.LOSS)


def seams(raw, rated):
    """Match ranks at one edge. Move the entire suffix with its first value."""
    order = raw.argsort(axis=1, kind="stable")
    rows = np.arange(len(raw))[:, None]
    templates = []
    for cut in (1, 2, 3):
        left = order[:, :, cut-1]
        right = order[:, :, cut]
        for source in (right, right[:, ::-1]):
            paths_at_cut = raw.copy()
            paths_at_cut[rows, left, cut:] = raw[rows, source, cut:]
            templates.append(laws.summarize(paths_at_cut, rated))
    return np.stack(templates, axis=1)


def transport(base, target, templates):
    direction = templates - base[:, None]
    linear = np.einsum("nki,ni->nk", direction, (target-base)*study.LOSS)
    curvature = (direction**2) @ study.LOSS + PENALTY
    alpha = np.clip(linear / curvature, 0., 1.)
    gain = alpha * (2*linear - curvature*alpha)
    index = np.arange(len(base)), gain.argmax(axis=1)
    amount = alpha[index]
    output = base + amount[:, None] * direction[index]
    return output, np.where(amount > 0, index[1], -1), amount


def estimate(train, test, raw, rated):
    results, records, priors = {}, {}, {}
    for center in CENTERS:
        prev = calibrate(train, test, center, rule="forecast")[0]
        results["c21" if center == "v17" else center] = mixture(test, prev, center)
        weights, initial = calibrate(train, test, center)
        priors[center] = weights
        if center == "v17":
            records["w22"] = weights
            results["v22"] = mixture(test, weights)
            results["static"] = mixture(test, initial)
    for key, rule in (("v21", "forecast"), ("shape", "joint")):
        w = calibrate(train, test, pair=laws.SHAPE, rule=rule)[0]
        results[key] = mixture(test, w, pair=laws.SHAPE)
    results["anchor"] = mixture(test, calibrate(train, test, rule="anchor")[0])

    target = predict(train, test)
    records["target"] = target
    for center in CENTERS:
        w = projection(test, target, priors[center], center)
        results["v23" if center == "v17" else center+"_projection"] = mixture(test, w, center)
        if center == "v17":
            records["w23"] = w
    for group in ("weather", "state", "distribution"):
        predicted = predict(train, test, omit=group)
        w = projection(test, predicted, priors["v17"])
        results["no_"+group] = mixture(test, w)
    results["direct"] = mixture(test, predict(train, test, direct=True))

    local = seams(raw, rated)
    catalog = {"v24": local, "same": local[:, ::2], "opposite": local[:, 1::2],
               "middle": local[:, 2:4], "average": local.mean(axis=1, keepdims=True),
               "whole": np.stack([test[k] for k in WHOLE], axis=1)}
    for label, templates in catalog.items():
        results[label], choice, amount = transport(results["v23"], target, templates)
        if label == "v24":
            records.update(choice=choice, amount=amount)
    return results, records
