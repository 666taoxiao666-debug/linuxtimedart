"""Frozen Step 2: archive admission, causal roster, synchronized scenarios and inference."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import heapq
import itertools
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np

from scripts import latency_voi_step1_lib as parent

HOUR = parent.HOUR
LEVELS = np.array(parent.QUANTILES)
GRID = (np.arange(51) + 0.5) / 51
METHODS = ("power_only", "power_coverage", "direct")
MODES = ("static", "ACI")
SEGMENTS = ("B1", "B2", "B3", "V1", "V2")
EPS = 1e-8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def exact_path(root, name, allowed):
    root = Path(root).absolute()
    if root.resolve() != root or any(parent.forbidden_part(p) for p in root.parts):
        raise ValueError(f"Forbidden or redirected root: {root}")
    if (name not in allowed or not name or PurePosixPath(name).is_absolute() or PurePosixPath(name).as_posix() != name
            or any(c in name for c in "*?[]:\\")):
        raise ValueError(f"Not an exact allowlisted path: {name}")
    return parent.exact_path(root, name, allowed)


def cell_axes(spec, smoke=False):
    a = spec["axes"]
    return list(itertools.product(a["backbones"], a["seeds"][:1] if smoke else a["seeds"],
                                  a["infos"], [d for d in a["delays_h"] if not smoke or d in (6, 15)]))


def pack_name(farm, cell):
    backbone, seed, info, delay = cell
    return f"marginals/{farm}/{backbone}/{seed}/{info}_mix_d{delay}.npz"


def schema(keys, delays):
    if keys:
        fields = ["issue", "turbine", "available", "target_end", "truth", "eval_mask",
                  "scoring_issue", "scoring_units"] + [f"m_d{d}" for d in delays]
        names = {"units", "quantile_levels"}
    else:
        fields = ["point", "residual", "quantiles", "source"]
        names = set()
    return names.union(f"{s}_{f}" for s in SEGMENTS for f in fields)


def inspect_archive(path, entry, names):
    require(path.stat().st_size == entry["bytes"] and parent.file_sha(path) == entry["sha256"],
            f"Archive identity mismatch: {path}")
    require(set(entry["members"]) == names, f"Unregistered member schema: {path}")
    with zipfile.ZipFile(path) as archive:
        files = archive.namelist()
        require(len(files) == len(names) and set(files) == {n + ".npy" for n in names},
                f"Archive member list mismatch: {path}")
        for name, desc in entry["members"].items():
            with archive.open(name + ".npy") as member:
                version = np.lib.format.read_magic(member)
                require(version in ((1, 0), (2, 0)), "Unexpected NPY header")
                reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape, _, dtype = reader(member)
                require(list(shape) == desc["shape"] and str(dtype) == desc["dtype"]
                        and not dtype.hasobject, f"Bad array header: {path}/{name}")


class Members:
    """Only this interface opens numerical NPZ members; the admission pass reads ZIP headers."""
    def __init__(self, path, phase):
        require(phase in ("smoke", "select", "accept"), "Invalid member phase")
        self.path = path
        self.segments = SEGMENTS if phase == "accept" else SEGMENTS[:-1]

    def __enter__(self):
        self.archive = np.load(self.path, allow_pickle=False)
        return self

    def __exit__(self, *exc):
        self.archive.close()

    def read(self, name):
        if name not in ("units", "quantile_levels") and name.partition("_")[0] not in self.segments:
            raise PermissionError(f"Member is sealed: {name}")
        return self.archive[name]


def admit(root, spec):
    pins = spec["input"]["sha256_raw"]
    docs = {}
    for name, pin in pins.items():
        raw = exact_path(root, name, pins).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == pin, f"Raw SHA256 mismatch: {name}")
        docs[name] = json.loads(raw)
    done, registry = docs["completed.json"], docs["registry.json"]
    require(done["status"] == "COMPLETED" and done["mode"] == "formal" and done["gate"]
            and done["entries"] == len(registry) and done["entries"] == 3474
            and docs["results.json"]["step2_gate"]["enter_step2"]
            and done["code"]["protocol_sha256"] == spec["input"]["step1_protocol_sha256_lf"]
            and done["results_sha256"] == pins["results.json"]
            and done["registry_sha256"] == pins["registry.json"], "Invalid Step 1 completion")
    paths = {}
    for farm in spec["axes"]["utc_edges"]:
        paths[f"marginals/{farm}/keys.npz"] = True
        paths.update({pack_name(farm, cell): False for cell in cell_axes(spec)})
    for name, is_key in paths.items():
        inspect_archive(exact_path(root, name, paths), registry[name],
                        schema(is_key, spec["axes"]["delays_h"]))
    return {name: registry[name]["sha256"] for name in paths}


def validate_keys(issue, turbine, target, available, units):
    require(issue.ndim == 1 and turbine.shape == issue.shape and np.isin(turbine, units).all(),
            "Unregistered turbine or invalid keys")
    same = (issue[1:] == issue[:-1]) & (turbine[1:] == turbine[:-1])
    orders = ((issue, turbine), (turbine, issue))
    require(not same.any() and any(np.array_equal(np.lexsort(order), np.arange(len(issue)))
                                   for order in orders), "Unordered or duplicate issue/turbine keys")
    require(target.shape == available.shape == (len(issue), 4)
            and np.array_equal(target, issue[:, None] + HOUR * np.arange(1, 5))
            and np.all(available >= target + HOUR), "Invalid target or label availability")


def index_grid(issue, turbine, units):
    times, row = np.unique(issue, return_inverse=True)
    matrix = np.full((len(times), len(units)), -1, dtype=np.int32)
    matrix[row, np.searchsorted(units, turbine)] = np.arange(len(row))
    return times, matrix


def announced_rosters(schedule, historical_issue, historical_units, available, registered):
    """The only membership lookup is for t-24h and available <= t."""
    times, rows = index_grid(historical_issue, historical_units, registered)
    groups = defaultdict(list)
    for i, t in enumerate(schedule):
        pos = np.searchsorted(times, t - 24 * HOUR)
        if pos == len(times) or times[pos] != t - 24 * HOUR:
            continue
        members = np.flatnonzero(rows[pos] >= 0)
        members = members[np.all(available[rows[pos, members]] <= t, axis=1)]
        if len(members) >= 2:
            groups[tuple(members)].append(i)
    return groups


def pit(curves, truth):
    """Inverse empirical curve with midpoint probability on an exact plateau."""
    y = truth[..., None]
    less = (curves < y).sum(axis=-1)
    through = (curves <= y).sum(axis=-1)
    left = np.maximum(less - 1, 0)
    right = np.minimum(less, len(LEVELS) - 1)
    lo = np.take_along_axis(curves, left[..., None], axis=-1)[..., 0]
    hi = np.take_along_axis(curves, right[..., None], axis=-1)[..., 0]
    frac = np.divide(truth - lo, hi - lo, out=np.zeros_like(lo, dtype=float), where=hi > lo)
    value = LEVELS[left] + frac * (LEVELS[right] - LEVELS[left])
    ties = through > less
    value = np.where(ties, (LEVELS[right] + LEVELS[np.maximum(through - 1, 0)]) / 2, value)
    return np.where(through == 0, 0., np.where(less == len(LEVELS), 1., value))


def weights(power_group, bits, target, bit, k):
    parent_mask = power_group == target
    fallback = not parent_mask.any()
    if fallback:
        parent_mask = np.ones_like(parent_mask)
    child = parent_mask & (bits == bit)
    n = int(child.sum())
    base = parent_mask / parent_mask.sum()
    return base, (k * base + child) / (n + k), n, fallback


def scenario_ranks(pits, times, probability):
    cum = np.cumsum(probability)
    cum[-1] = 1.
    draws = np.searchsorted(cum, GRID, side="left")
    tie_shape = (len(GRID), pits.shape[1])
    order = np.lexsort((np.broadcast_to(np.arange(len(GRID))[:, None], tie_shape),
                        np.broadcast_to(times[draws, None], tie_shape), pits[draws]), axis=0)
    return np.argsort(order, axis=0)


_GRID_HI = np.searchsorted(LEVELS, GRID).clip(1, len(LEVELS) - 1)
_GRID_FRAC = ((GRID - LEVELS[_GRID_HI - 1]) / (LEVELS[_GRID_HI] - LEVELS[_GRID_HI - 1])).clip(0, 1)


def scenario_sums(current, ranks):
    hi = _GRID_HI[ranks].T
    frac = _GRID_FRAC[ranks].T
    lo_kw = np.take_along_axis(current, (hi - 1)[None, :, :], axis=2)
    hi_kw = np.take_along_axis(current, hi[None, :, :], axis=2)
    return np.sort((lo_kw + frac[None, :, :] * (hi_kw - lo_kw)).sum(axis=1), axis=1)


class Feedback:
    def __init__(self):
        self.alpha = np.full(3, 0.1)
        self.pending = []
        self.consumed = 0

    def enqueue(self, available, origin, intervals, row):
        heapq.heappush(self.pending, (int(available), int(origin), row, intervals.copy()))

    def mature(self, now, outcomes):
        while self.pending and self.pending[0][0] <= now:
            _, _, row, bounds = heapq.heappop(self.pending)
            y = outcomes[row]
            if np.isfinite(y):
                miss = (y < bounds[:, 0]) | (y > bounds[:, 1])
                self.alpha = np.clip(self.alpha + .01 * (.10 - miss), .02, .40)
                self.consumed += 1


def interval(sorted_values, alpha):
    pos = np.array([alpha / 2, 1 - alpha / 2]) * (len(sorted_values) - 1)
    left = pos.astype(int)
    return sorted_values[left] + (pos - left) * (sorted_values[np.ceil(pos).astype(int)] - sorted_values[left])


@dataclass(frozen=True, order=True)
class Parameters:
    power_bins: int = 3
    shrinkage_k: int = 40
    memory_W: int = 256

    def tag(self):
        return f"b{self.power_bins}-k{self.shrinkage_k}-w{self.memory_W}"


def ns(date):
    return int(np.datetime64(date, "ns").astype(np.int64))


class Farm:
    """Immutable geometry shared across settings. Indices always refer to original artifact rows."""
    def __init__(self, root, spec, farm, phase, allow):
        self.farm = farm
        self.phase = phase
        self.split = "V2" if phase == "accept" else "V1"
        self.unit_kw = spec["evaluation"]["rated_kw_per_turbine"][farm]
        edges = [ns(x) for x in spec["axes"]["utc_edges"][farm]]
        self.cutoff = edges[0]
        start, stop = edges[1:] if self.split == "V2" else edges[:2]
        self.schedule = np.arange(start, stop - 3 * HOUR, HOUR, dtype=np.int64)
        if phase == "smoke":
            self.schedule = self.schedule[:240]
        name = f"marginals/{farm}/keys.npz"
        with Members(exact_path(root, name, allow), phase) as keys:
            units = keys.read("units")
            require(np.array_equal(units, np.unique(units))
                    and np.array_equal(keys.read("quantile_levels"), LEVELS), "Units/levels mismatch")
            segments = {}
            for s in keys.segments:
                issue, turbine, end, avail = (keys.read(f"{s}_{f}") for f in
                                              ("issue", "turbine", "target_end", "available"))
                validate_keys(issue, turbine, end, avail, units)
                segments[s] = (issue, turbine, avail)
            train_units = np.unique(np.concatenate([segments[s][1] for s in ("B1", "B2", "B3")]))
            prev = "V1" if self.split == "V2" else "B3"
            old_time, old_unit, old_avail = (np.concatenate([segments[prev][k], segments[self.split][k]])
                                              for k in range(3))
            registered = np.isin(old_unit, train_units)
            self.groups = announced_rosters(self.schedule, old_time[registered], old_unit[registered],
                                            old_avail[registered], units)
            self.units = units
            self.slices = {}
            self.raw_truth = {}
            self.bits = {}
            for s in ("B2", "B3", self.split):
                issue = segments[s][0]
                if s == self.split:
                    keep = (issue >= start) & (issue <= self.schedule[-1])
                elif phase == "smoke":
                    keep = issue >= np.unique(issue)[-min(384, len(np.unique(issue)))]
                else:
                    keep = slice(None)
                self.slices[s] = keep
                self.raw_truth[s] = keys.read(f"{s}_truth")
                self.bits[s] = {d: keys.read(f"{s}_m_d{d}")[keep] for d in spec["axes"]["delays_h"]}
            def train_arrays(k):
                return np.concatenate([segments[s][k][self.slices[s]] for s in ("B2", "B3")])
            hist_issue, hist_unit, self.hist_available = (train_arrays(k) for k in range(3))
            self.origins, self.hist_rows = index_grid(hist_issue, hist_unit, units)
            self.hist_truth = np.concatenate([self.raw_truth[s][self.slices[s]] for s in ("B2", "B3")])
            self.template_id = parent.key_hash(hist_issue, hist_unit, self.hist_available, self.hist_truth)
            keep = self.slices[self.split]
            cur_issue, cur_unit, cur_avail = (x[keep] for x in segments[self.split])
            times, matrix = index_grid(cur_issue, cur_unit, units)
            self.rows = np.full((len(self.schedule), len(units)), -1, np.int32)
            pos = np.searchsorted(self.schedule, times)
            require(np.array_equal(self.schedule[pos], times), "Off-grid issue")
            self.rows[pos] = matrix
            self.truth = self.raw_truth[self.split][keep]
            self.available = cur_avail
            self.score_mask = keys.read(f"{self.split}_eval_mask")[keep]
        self.count = np.zeros(len(self.schedule), np.int32)
        self.roster = np.zeros(self.rows.shape, bool)
        self.row_ok = np.zeros(len(self.schedule), bool)
        self.y = np.full((len(self.schedule), 4), np.nan)
        self.due = np.zeros((len(self.schedule), 4), np.int64)
        self.history = {}
        for members, ticks in self.groups.items():
            ticks = np.asarray(ticks)
            self.count[ticks] = len(members)
            self.roster[np.ix_(ticks, members)] = True
            rows = self.rows[np.ix_(ticks, members)]
            valid = (rows >= 0).all(axis=1)
            self.row_ok[ticks] = valid
            if valid.any():
                r = rows[valid]
                good = self.score_mask[r].all(axis=1) & np.isfinite(self.truth[r]).all(axis=1)
                self.y[ticks[valid]] = np.where(good, self.truth[r].sum(axis=1, dtype=float), np.nan)
                self.due[ticks[valid]] = self.available[r].max(axis=1)
            hist = self.hist_rows[:, members]
            self.history[members] = np.flatnonzero((hist >= 0).all(axis=1))

    def eligible(self, members, h, finite):
        inds = self.history[members]
        rows = self.hist_rows[np.ix_(inds, members)]
        good = finite[rows, h].all(axis=1)
        return inds[good]

    def domain(self, train_ok, current_ok):
        good = np.zeros((len(self.schedule), 4), bool)
        supported = np.zeros_like(good)
        for members, ticks in self.groups.items():
            ticks = np.asarray(ticks)
            ticks = ticks[self.row_ok[ticks]]
            rows = self.rows[np.ix_(ticks, members)]
            good[ticks] = current_ok[rows].all(axis=1)
            for h in range(4):
                supported[ticks, h] = len(self.eligible(members, h, train_ok)) >= 20
        return good, supported


def load_curves(reader, geom, split, validate):
    q = reader.read(f"{split}_quantiles")
    if validate:
        point, resid, source = (reader.read(f"{split}_{suffix}") for suffix in ("point", "residual", "source"))
        truth = geom.raw_truth[split]
        require(q.shape == truth.shape + (len(LEVELS),)
                and point.shape == resid.shape == source.shape == truth.shape, "Marginal row shape")
        require(np.array_equal(resid, truth - point, equal_nan=True), "Raw residual/label identity")
        finite = np.isfinite(q).all(axis=2)
        require(np.isin(source, [0, 1, 2]).all() and np.array_equal(source != 2, finite)
                and np.isnan(q[~finite]).all() and not (np.diff(q, axis=2) < 0).any(),
                "Non-monotone quantiles or inconsistent missing flag")
    return q[geom.slices[split]]


def load_cell(root, allowed, g, cell, validate=False):
    name = pack_name(g.farm, cell)
    with Members(exact_path(root, name, allowed), g.phase) as reader:
        train = np.concatenate([load_curves(reader, g, s, validate) for s in ("B2", "B3")])
        current = load_curves(reader, g, g.split, validate)
    train_ok = np.isfinite(train[..., 0]) & np.isfinite(g.hist_truth) & (g.hist_available <= g.cutoff)
    return train, current, train_ok


def shared_domain(root, allowed, geom, cells):
    good = np.ones((len(geom.schedule), 4), bool)
    support = good.copy()
    cached = {}
    for cell in cells:
        _, current, train_ok = load_cell(root, allowed, geom, cell, validate=True)
        current_ok = np.isfinite(current[..., 0])
        fingerprint = parent.key_hash(train_ok, current_ok)
        if fingerprint not in cached:
            cached[fingerprint] = geom.domain(train_ok, current_ok)
        valid, enough = cached[fingerprint]
        good &= valid
        support &= enough
    return good, support


def field_bit(bits, rows):
    found = bits[rows]
    require((found == found[:, :1]).all(), "Target coverage differs across requested turbines")
    return found[:, 0]


def distributions(g, cell, param, train, current, finite, common, h):
    """Group by roster/bin for cached template projections and batched current-curve interpolation."""
    delay = cell[-1]
    train_bits = np.concatenate([g.bits[s][delay][:, h] for s in ("B2", "B3")])
    now_bits = g.bits[g.split][delay][:, h]
    pits = pit(train[:, h], g.hist_truth[:, h])
    # The direct arm needs an order statistic of its own residual distribution for each roster.
    direct = {}
    scenarios = np.empty((len(g.schedule), 2, len(GRID)))
    support = np.zeros((len(g.schedule), 3), np.int32)
    regime = np.full(len(g.schedule), -1, np.int8)
    center = np.full(len(g.schedule), np.nan)
    for members, ticks in g.groups.items():
        ticks = np.asarray(ticks)
        ticks = ticks[common[ticks, h]]
        if not len(ticks):
            continue
        library = g.eligible(members, h, finite)[-param.memory_W:]
        require(len(library) >= 20, "Common support disagrees with template")
        ref = g.hist_rows[np.ix_(library, members)]
        ix = g.rows[np.ix_(ticks, members)]
        kw = g.unit_kw * len(members)
        reference_center = train[ref, h, 6].sum(axis=1)
        power = reference_center / kw
        edges = np.unique(np.quantile(power, np.arange(1, param.power_bins) / param.power_bins))
        train_bins = np.searchsorted(edges, power, side="right")
        cur = current[ix, h]
        center[ticks] = cur[:, :, 6].sum(axis=1)
        target = np.searchsorted(edges, center[ticks] / kw, side="right")
        bits = field_bit(train_bits, ref)
        bit = field_bit(now_bits, ix)
        regime[ticks] = bit
        residuals = np.sort(g.hist_truth[ref, h].sum(axis=1, dtype=float) - reference_center)
        for t in ticks:
            direct[t] = residuals
        for power_bin, covered in np.unique(np.column_stack([target, bit]), axis=0):
            which = (target == power_bin) & (bit == covered)
            base, adjusted, n, fallback = weights(train_bins, bits, power_bin, covered, param.shrinkage_k)
            idx = ticks[which]
            support[idx] = [len(library), n, fallback]
            for j, prob in enumerate((base, adjusted)):
                ranks = scenario_ranks(pits[ref], g.origins[library], prob)
                scenarios[idx, j] = scenario_sums(cur[which], ranks)
    return scenarios, direct, center, support, regime


def replay(g, cell, param, train, current, finite, common):
    bounds = np.full((len(g.schedule), 4, 3, 2, 2), np.nan)
    supports = np.zeros((len(g.schedule), 4, 3), np.int32)
    bits = np.full(common.shape, -1, np.int8)
    consumed = []
    for h in range(4):
        sc, direct, center, supports[:, h], bits[:, h] = distributions(
            g, cell, param, train, current, finite, common, h)
        feedback = Feedback()
        for i, t in enumerate(g.schedule):
            feedback.mature(t, g.y[:, h])
            if not common[i, h]:
                continue
            for method, values in enumerate((sc[i, 0], sc[i, 1], direct[i])):
                pair = bounds[i, h, method]
                offset = center[i] if method == 2 else 0.
                pair[0] = interval(values, .1) + offset
                pair[1] = interval(values, feedback.alpha[method]) + offset
            issued = bounds[i, h]
            require(np.isfinite(issued).all() and (issued[..., 0] <= issued[..., 1]).all(),
                    "Invalid issued interval")
            feedback.enqueue(g.due[i, h], t, issued[:, 1], i)
        consumed.append(feedback.consumed)
    return dict(bounds=bounds, support=supports, regime=bits, consumed=np.asarray(consumed))


def metrics(bounds, y, capacity):
    lo, hi = bounds[..., 0], bounds[..., 1]
    truth = y[:, :, None, None]
    width = hi - lo
    score = width + 20 * (np.maximum(lo - truth, 0) + np.maximum(truth - hi, 0))
    hit = ((lo <= truth) & (truth <= hi)).astype(float)
    denom = np.maximum(capacity, 1)[:, None, None, None]
    return np.stack((score / denom, hit, width / denom, score, width), axis=-1)


def choose(incumbent, rows):
    base = rows[incumbent]
    eligible = [(p, m) for p, m in rows.items() if m is not None and
                base["is"][1] - m["is"][1] > EPS and m["error"][1] <= base["error"][1] + EPS
                and m["fraction"] >= base["fraction"] - EPS]
    if not eligible:
        return incumbent
    best = min(m["is"][1] for _, m in eligible)
    return min((p for p, m in eligible if m["is"][1] <= best + EPS),
               key=lambda p: (p.power_bins, -p.shrinkage_k, p.memory_W))


def select(evaluate, record):
    p = Parameters()
    measured = {p: evaluate(p)}
    for round_number in (1, 2):
        m = measured[p]
        if m is None or all(m["is"][j] - m["is"][1] > EPS and m["error"][1] <= m["error"][j] + EPS
                            for j in (0, 2)):
            break
        if round_number == 1:
            options = [Parameters(p.power_bins, k, p.memory_W) for k in (20, 40, 80)]
        elif m["sparse"] > .25:
            options = [Parameters(b, p.shrinkage_k, p.memory_W) for b in (2, 3, 4)]
        else:
            options = [Parameters(p.power_bins, p.shrinkage_k, w) for w in (128, 256, 512)]
        record(round_number, p, m, options)
        for option in options:
            if option not in measured:
                measured[option] = evaluate(option)
        p = choose(p, {v: measured[v] for v in options})
    return p, {p.tag(): m for p, m in measured.items()}


def paired_bootstrap(timeline, rows, valid, spec, by_day):
    """rows: time x h x backbone x arm x [IS,hit]. A draw shares all axes and its divisor."""
    if by_day:
        axis = timeline // (24 * HOUR)
        inverse = axis - axis[0]
        length = int(axis[-1] - axis[0] + 1)
        block, minimum = spec["primary_days"], spec["min_populated_days"]
    else:
        keep = valid.any(axis=1)
        rows, valid = rows[keep], valid[keep]
        length = len(rows)
        inverse = np.arange(length)
        block, minimum = spec["sensitivity_issues"], spec["min_distinct_issues"]
    counts = np.zeros(length)
    sums = np.zeros((length,) + rows.shape[2:])
    np.add.at(counts, inverse, valid.sum(axis=1))
    np.add.at(sums, inverse, np.where(valid[..., None, None, None], rows, 0).sum(axis=1))
    if (counts > 0).sum() < minimum:
        return None
    rng = np.random.default_rng(spec["seed"])
    # Prefix sums give the exact same circular moving blocks without materializing every sampled issue.
    def prefix(a):
        a = np.concatenate((a, a[:block]), axis=0)
        return np.concatenate((np.zeros_like(a[:1]), np.cumsum(a, axis=0)), axis=0)
    ps, pc = prefix(sums), prefix(counts)
    full, tail = divmod(length, block)
    draws = []
    for offset in range(0, spec["replicates"], 32):
        size = min(32, spec["replicates"] - offset)
        starts = rng.integers(length, size=(size, full + bool(tail)))
        ix = starts[:, :full]
        s, c = (ps[ix + block] - ps[ix]).sum(axis=1), (pc[ix + block] - pc[ix]).sum(axis=1)
        if tail:
            ix = starts[:, -1]
            s += ps[ix + tail] - ps[ix]
            c += pc[ix + tail] - pc[ix]
        pooled = s[c > 0] / c[c > 0, None, None, None]
        pooled[..., 1] = np.abs(pooled[..., 1] - .90)
        draws.extend(pooled[:, :, [0, 2], :] - pooled[:, :, 1:2, :])
    if not draws:
        return None
    return dict(valid_draws=len(draws), bounds=np.quantile(draws, spec["ci"], axis=0).tolist())


def farm_gate(ci, errors):
    if ci is None or errors is None:
        return None
    score_lower = np.asarray(ci["bounds"])[0, :, :, 0]
    return bool((score_lower > 0).all() and (errors[:, 1:2] <= errors[:, [0, 2]] + EPS).all())


def overall_gate(farms):
    yes = sum(v is True for v in farms.values())
    unknown = sum(v is None for v in farms.values())
    return "PASS" if yes >= 2 else ("INSUFFICIENT" if yes + unknown >= 2 else "NEGATIVE")
