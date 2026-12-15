"""Prequential drift in the marginal value of power corrections."""
from __future__ import annotations

import numpy as np

from scripts import paired_gain_v2 as v2
from scripts.latency_voi_step1_lib import HOUR

GRID = np.array([1, 2, 4, 8, 16]) / 400
BASE = ("LUG", "direct", "response", "selective", "calibrated")
JOINT = ("direct", "response", "selective", "calibrated", "static", "forced")
CONTROLS = ("no_weather", "no_state", "fast", "slow", "average", "no_penalty", "late")


def prior(table, value, forced, rated):
    """Use one archived direction per cell and a separate stability charge per size."""
    profit = table[..., 0] - table[..., 1] - table[..., 2]
    side = (forced < 0).astype(int)
    columns = 2 * np.arange(5) + side[:, None]
    rows = np.arange(len(side))[:, None]
    seven = profit[:, rows, columns]
    mean = (seven[0] + value[rows, columns]) / 2
    charge = seven[0] - seven.min(axis=0)
    widths = np.diff(GRID * rated, prepend=0)
    q = .5 + .5 * np.diff(mean, axis=-1, prepend=0) / widths
    if (not np.isfinite(q).all() or q.min() < -1e-8 or q.max() > 1 + 1e-8
            or np.diff(q, axis=-1).max() > 1e-8 or np.any(forced == 0)):
        raise ValueError("Invalid marginal support or direction")
    return q.clip(0, 1), charge, np.sign(forced)


def coverage(error, rated):
    """Fraction of each proposed step covered by the signed residual."""
    grid = GRID * rated
    left = np.r_[0., grid[:-1]]
    return ((error[..., None] - left) / (grid - left)).clip(0, 1)


def contexts(direction, state, weather, arm):
    # Delays stay isolated. Horizons 1–2 and 3–4 share feedback within a delay.
    group = (np.arange(5)[:, None] * 2 + np.arange(4) // 2) * 2 + (direction < 0)
    if arm != "no_state":
        group = group * 3 + state
    if arm != "no_weather":
        group = group * 3 + (weather >= .25) + (weather > -.25)
    return group


def history(issue, group, innovation, extra=0):
    """A vote is a mean per mature origin and context. Decay includes gaps."""
    stamps, origin = np.unique(issue, return_inverse=True)
    hours = (stamps - stamps[0]) / HOUR
    ready = hours + 5 + extra
    groups = int(group.max()) + 1
    index = (origin[:, None, None] * groups + group).ravel()
    size = len(stamps) * groups
    counts = np.bincount(index, minlength=size)
    votes = np.empty((size, 6))
    votes[:, 0] = counts > 0
    for j in range(5):
        sums = np.bincount(index, innovation[..., j].ravel(), minlength=size)
        votes[:, j + 1] = sums / np.maximum(1, counts)
    votes = votes.reshape(len(stamps), groups, 6)
    half = np.array([72., 672.])[:, None, None]
    shrink = np.array([32., 128.])[:, None, None]
    accum = np.zeros((2, groups, 6))
    # Admit a vote only after the fourth label has matured, including at equality.
    result = np.empty((2, len(stamps), groups, 5))
    previous = hours[0]
    cursor = 0
    for i, now in enumerate(hours):
        accum *= np.exp2((previous - now) / half)
        while cursor < len(stamps) and ready[cursor] <= now:
            accum += votes[cursor] * np.exp2((ready[cursor] - now) / half)
            cursor += 1
        result[:, i] = accum[..., 1:] / (accum[..., :1] + shrink)
        previous = now
    return result[:, origin[:, None, None], group]


def agreement(fast, slow):
    common = np.sign(fast) * np.minimum(abs(fast), abs(slow))
    return np.where(fast * slow > 0, common, 0.)


def choose(q, change, charge, direction, rated):
    adjusted = (q + np.clip(change, -.04, .04)).clip(0., 1.)
    support = np.minimum.accumulate(adjusted, axis=-1)
    widths = np.diff(GRID * rated, prepend=0)
    utility = (np.cumsum((2 * support - 1) * widths, axis=-1) - charge).round(10)
    proposal = direction * (GRID * rated)[utility.argmax(axis=-1)]
    return np.where(utility.max(axis=-1) > 0, proposal, 0.), proposal


def replay(issue, residual, cells, weather, policy, rated):
    table, penalty, sign = policy
    q, charge, direction = table[cells], penalty[cells], sign[cells]
    innovation = coverage(direction * residual, rated) - q
    state = (cells // 15) % 3
    group = contexts(direction, state, weather, "dynamic")
    fast, slow = history(issue, group, innovation)
    drift = agreement(fast, slow)
    actions = {}

    def decide(delta, cost=charge):
        return choose(q, delta, cost, direction, rated)[0]

    actions["dynamic"], actions["forced"] = choose(q, drift, charge, direction, rated)
    actions.update(static=decide(0.), fast=decide(fast), slow=decide(slow),
                   average=decide((fast + slow) / 2), no_penalty=decide(drift, 0.))
    for name in ("no_weather", "no_state", "late"):
        other = contexts(direction, state, weather, name)
        updates = history(issue, other, innovation, extra=168 if name == "late" else 0)
        actions[name] = decide(agreement(*updates))
    return actions, drift


def score(issue, truth, pred):
    loss = {k: abs(truth[:, None, :] - arr).mean(axis=(1, 2)) for k, arr in pred.items()}
    gains = {k: v2.difference(issue, v - loss["dynamic"]) for k, v in loss.items() if k != "dynamic"}
    return dict(windows=len(issue), origins=len(np.unique(issue)),
                mae={k: float(v.mean()) for k, v in loss.items()}, gains=gains)


def decisions(results, smoke):
    if smoke:
        return {}
    targets = {k: (k,) for k in ("LUG", *JOINT, *CONTROLS)}
    targets.update(joint=JOINT, replace=(*JOINT, "LUG"), full=(*JOINT, "LUG", *CONTROLS))
    verdict = {}
    for label, arms in targets.items():
        passing = []
        for farm, record in results.items():
            bounds = [record["V2"]["gains"][k]["days7"] for k in arms]
            if all(interval is not None and interval[0] > 0 for interval in bounds):
                passing.append(farm)
        verdict[label] = dict(farms=passing, passed=len(passing) >= 2)
    return verdict
