"""Causal farm-level interval combination and paired development inference."""
from bisect import bisect_left, insort
from collections import deque
import heapq
import math

import numpy as np

from scripts import latency_voi_step2_lib as S
from scripts import latency_voi_step2b_lib as B


class OrderedWindow:
    """FIFO membership, with exact order statistics for the two calibration windows."""

    def __init__(self, size):
        self.queue = deque(maxlen=size)
        self.sorted = []

    def add(self, value):
        if len(self.queue) == self.queue.maxlen:
            self.sorted.pop(bisect_left(self.sorted, self.queue[0]))
        self.queue.append(value)
        insort(self.sorted, value)

    def median(self):
        n = len(self.sorted)
        return (self.sorted[(n - 1) // 2] + self.sorted[n // 2]) / 2

    def conformal90(self):
        return self.sorted[math.ceil(0.9 * (len(self.sorted) + 1)) - 1]


class LossHistory:
    def __init__(self, window, weights):
        self.records = deque(maxlen=window)
        # Rows 0 and 1 are the two regimes. Row 2 holds warm-up records.
        self.sums = np.zeros((3, len(weights)))
        self.preference = sorted(range(len(weights)), key=lambda j: (abs(j - len(weights) // 2), -j))

    def add(self, regime, losses):
        if len(self.records) == self.records.maxlen:
            group, previous = self.records[0]
            self.sums[group] -= previous
        self.records.append((regime, losses))
        self.sums[regime] += losses

    def best(self, objective):
        threshold = objective.min() + 1e-12
        return next(j for j in self.preference if objective[j] <= threshold)

    def indices(self, regime, rule):
        if len(self.records) < rule["minimum_history"]:
            return self.preference[0], self.preference[0]
        pooled = self.sums.sum(axis=0) / len(self.records)
        global_index = self.best(pooled)
        if regime < 0:
            return global_index, global_index
        return self.best(self.sums[regime] + rule["pseudo_count"] * pooled), global_index


def replay(issue, due, truth, capacity, sources, window, rule):
    """One horizon/cell. sources axes: UTC, [old full, LG, LUG], [lower, upper]."""
    weights = np.asarray(rule["weights_LUG"])
    old, lg, lug = sources.transpose(1, 0, 2)
    live = np.isfinite(lg).all(axis=1) & np.isfinite(lug).all(axis=1)
    S.require(np.all(capacity[live] > 0) and np.all(due[live] > issue[live]), "Invalid issuance metadata")
    S.require(np.array_equal(np.isfinite(sources).all(axis=-1), np.isfinite(sources).any(axis=-1))
              and not np.isinf(sources).any()
              and not np.any(sources[..., 0] > sources[..., 1]), "Invalid archived endpoints")
    blends = (1 - weights[:, None]) * lg[:, None, :] + weights[:, None] * lug[:, None, :]
    center = lug.mean(axis=1)
    scale = np.maximum((lug[:, 1] - lug[:, 0]) / 2, rule["scale_floor_capacity_fraction"] * capacity)
    gaps = OrderedWindow(rule["disagreement_memory"])
    scores = OrderedWindow(rule["conformal_memory"])
    history = LossHistory(window, weights)
    pending = []
    n = len(issue)
    bounds = np.full((n, 7, 2), np.nan)
    bounds[:, 2:5] = sources[:, [0, 2, 1]]
    regime = np.full(n, -1, np.int8)
    chosen = np.full((n, 2), np.nan)
    matured = np.zeros(n, np.int32)
    consumed = 0
    for i, now in enumerate(issue):
        while pending and pending[0][0] <= now:
            _, j = heapq.heappop(pending)
            y = truth[j]
            if np.isfinite(y):
                lo, hi = blends[j].T
                loss = hi - lo + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
                history.add(regime[j], loss / capacity[j])
                consumed += 1
        matured[i] = consumed
        # The conformal benchmark observes its own LUG-only issuance stream.
        # Its separate queue below runs even when LG is missing.
        if not live[i]:
            continue
        gap = np.abs(lug[i] - lg[i]).mean() / capacity[i]
        if len(gaps.queue) >= rule["minimum_history"]:
            regime[i] = int(gap > gaps.median())
        conditional, pooled = history.indices(regime[i], rule)
        chosen[i] = weights[[conditional, pooled]]
        bounds[i, [0, 5, 6]] = blends[i, [conditional, pooled, len(weights) // 2]]
        gaps.add(gap)
        heapq.heappush(pending, (due[i], i))

    pending = []
    for i, now in enumerate(issue):
        while pending and pending[0][0] <= now:
            _, j = heapq.heappop(pending)
            if np.isfinite(truth[j]):
                scores.add(abs(truth[j] - center[j]) / scale[j])
        if np.isfinite(center[i]):
            S.require(capacity[i] > 0 and due[i] > now, "Invalid LUG issuance metadata")
            bounds[i, 1] = lug[i]
            if len(scores.queue) >= rule["minimum_history"]:
                radius = scale[i] * scores.conformal90()
                bounds[i, 1] = [center[i] - radius, center[i] + radius]
            heapq.heappush(pending, (due[i], i))
    return bounds, regime, chosen, matured


def select_window(windows, summaries):
    first = windows[0]
    if len(windows) == 1 or any(row["means"] is None for s in summaries.values() for row in s.values()):
        return first
    def objective(w):
        # Per-farm backbone means on exactly the same paired domain.
        means = np.array([row["means"] for row in summaries[w].values()])
        return means[:, :, 0, 0].mean(), np.abs(means[:, :, 0, 1] - .90).mean()
    score, error = objective(first)
    alt_score, alt_error = objective(windows[1])
    return windows[1] if score - alt_score > 1e-8 and alt_error <= error + 1e-8 else first


def inference(issue, means, valid, evaluation):
    contrasts, primary = {}, []
    for j, name in enumerate(evaluation["arms"][1:], 1):
        # Parent bootstrap expects [control, candidate, control] with IS and hits.
        rows = means[:, :, :, [j, 0, j], :2]
        report = {}
        for label, by_day in (("days7", True), ("issues8", False)):
            ci = S.paired_bootstrap(issue, rows, valid, evaluation["bootstrap"], by_day)
            report[label] = None if ci is None else dict(
                valid_draws=ci["valid_draws"], bounds=np.asarray(ci["bounds"])[:, :, 0].tolist())
        flags = []
        for b in range(means.shape[2]):
            flag = None
            if valid.any():
                hits = means[:, :, b, :, 1][valid].mean(axis=0)
                ci = report["days7"]
                if not B.hygiene(abs(hits[0] - .9), abs(hits[j] - .9)):
                    flag = False
                elif ci and ci["valid_draws"] >= evaluation["minimum_draws"]:
                    flag = bool(ci["bounds"][0][b][0] > 0)
            flags.append(flag)
        report["pass_by_backbone"] = flags
        contrasts[name] = report
        if name in evaluation["primary"]:
            primary.extend(flags)
    passed = False if False in primary else (None if None in primary else True)
    return contrasts, passed
