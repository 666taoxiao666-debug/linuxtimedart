"""Causal dual-source fitting, field intervals and paired inference for Step 2b."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from scripts import latency_voi_step2_lib as S

ARMS = ("full", "LG", "LUG", "parent")
METRICS = ("normalized_IS", "hit", "normalized_width", "IS_kW", "width_kW")
COMPARATORS = ("full", "pool", "LG", "LUG", "parent", "old_LG", "old_LUG")
TOL = 1e-8


@dataclass(frozen=True)
class Params:
    shrinkage_m: int = 30
    gate_lambda: int = 30

    @property
    def tag(self):
        return f"m{self.shrinkage_m}-l{self.gate_lambda}"


def issue_ls(x, z, issue, fallback):
    times, inverse, count = np.unique(issue, return_inverse=True, return_counts=True)
    inv_n = 1.0 / count[inverse]
    den = float(np.sum(inv_n * x * x))
    w = float(np.clip(np.sum(inv_n * x * z) / den, 0, 1)) if den else fallback
    return dict(w=w, origins=len(times), denominator=den)


def fit_gate(points, truth, issue, bit, kw, strength):
    x = (points[:, 1] - points[:, 0]) / kw
    z = (truth - points[:, 0]) / kw
    parent = issue_ls(x, z, issue, 0.5)
    children = []
    for b in (0, 1):
        ix = bit == b
        c = issue_ls(x[ix], z[ix], issue[ix], parent["w"])
        n = c["origins"]
        c["w"] = (n * c["w"] + strength * parent["w"]) / (n + strength)
        children.append(c)
    return dict(parent=parent, child=children)


def center(points, bit, gate, arm):
    if arm == "LG":
        return points[:, 0]
    if arm == "LUG":
        return points[:, 1]
    w = (
        gate["parent"]["w"]
        if arm == "parent"
        else np.where(bit, gate["child"][1]["w"], gate["child"][0]["w"])
    )
    return points[:, 0] + w * (points[:, 1] - points[:, 0])


def shrink(parent, residual, issue, strength):
    n = len(np.unique(issue))
    if not n:
        return parent, 0
    return (n * np.quantile(residual, S.LEVELS) + strength * parent) / (n + strength), n


def bank(power, residual, issue, bit, strength):
    if len(np.unique(issue)) < 20:
        return None
    edges = np.unique(np.quantile(power, [1 / 3, 2 / 3]))
    bins = np.searchsorted(edges, power, side="right")
    parent = np.quantile(residual, S.LEVELS)
    tables, counts = [], []
    for k in range(len(edges) + 1):
        here = bins == k
        middle, n = shrink(parent, residual[here], issue[here], strength)
        table, ns = [], []
        for b in (0, 1):
            ix = here & (bit == b)
            q, count = shrink(middle, residual[ix], issue[ix], strength)
            table.append(q.tolist())
            ns.append(count)
        tables.append(table)
        counts.append([n, *ns])
    return dict(edges=edges.tolist(), q=tables, counts=counts)


def fit(points, truth, issue, turbine, available, bit, cutoff, kw, params):
    ix = (available <= cutoff) & np.isfinite(truth) & np.isfinite(points).all(axis=1)
    pts, y, t, u, b = points[ix], truth[ix], issue[ix], turbine[ix], bit[ix]
    gate = fit_gate(pts, y, t, b, kw, params.gate_lambda)
    model = dict(
        gate=gate,
        banks={},
        cutoff=int(cutoff),
        rows=int(ix.sum()),
        keys=S.parent.key_hash(t, u, available[ix]),
    )
    for arm in ARMS:
        p = center(pts, b, gate, arm)
        groups = {"farm": bank(p / kw, y - p, t, b, params.shrinkage_m)}
        for unit in np.unique(u):
            mask = u == unit
            local = bank(p[mask] / kw, (y - p)[mask], t[mask], b[mask], params.shrinkage_m)
            if local is not None:
                groups[str(int(unit))] = local
        model["banks"][arm] = groups
    return model


def curves(model, arm, points, turbine, bit, kw):
    p = center(points, bit, model["gate"], arm)
    out = np.full((len(p), len(S.LEVELS)), np.nan)
    both = np.isfinite(points).all(axis=1)
    for unit in np.unique(turbine):
        ix = both & (turbine == unit)
        groups = model["banks"][arm]
        b = groups.get(str(int(unit)), groups["farm"])
        if b is not None:
            k = np.searchsorted(b["edges"], p[ix] / kw, side="right")
            out[ix] = p[ix, None] + np.asarray(b["q"])[k, bit[ix].astype(int)]
    S.require(not (np.diff(out, axis=1) < -1e-10).any(), "Crossed marginal quantiles")
    return out


class Geometry:
    def __init__(self, root, farm, spec, phase, allowed):
        parent_spec = dict(
            axes=spec["axes"], evaluation=dict(rated_kw_per_turbine=spec["axes"]["rated_kw_per_turbine"])
        )
        self.field = g = S.Farm(root, parent_spec, farm, phase, allowed)
        self.segment = {}
        name = f"marginals/{farm}/keys.npz"
        with S.Members(S.exact_path(root, name, allowed), phase) as keys:
            for split in ("B2", "B3", g.split):
                sl = g.slices[split]
                issue = keys.read(split + "_issue")
                if split == "B3":
                    self.b3_start = int(issue.min())
                self.segment[split] = dict(
                    issue=issue[sl],
                    unit=keys.read(split + "_turbine")[sl],
                    due=keys.read(split + "_available")[sl],
                    y=g.raw_truth[split][sl],
                )
        b3 = self.segment["B3"]
        self.utc, self.rows = S.index_grid(b3["issue"], b3["unit"], g.units)
        self.candidates = {
            members: np.flatnonzero((self.rows[:, members] >= 0).all(axis=1)) for members in g.groups
        }


def pair_points(root, allowed, geo, phase, cell):
    g = geo.field
    back, seed, delay = cell
    arrays = {}
    for info in ("LG", "LUG"):
        name = S.pack_name(g.farm, (back, seed, info, delay))
        with S.Members(S.exact_path(root, name, allowed), phase) as reader:
            for s in geo.segment:
                pts = reader.read(s + "_point")
                S.require(pts.shape == g.raw_truth[s].shape, "Point/key row mismatch")
                if s in ("B2", "B3"):
                    residual = reader.read(s + "_residual")
                    S.require(
                        np.array_equal(residual, g.raw_truth[s] - pts, equal_nan=True), "OOF labels differ"
                    )
                arrays.setdefault(s, []).append(pts[g.slices[s]])
    return {s: np.stack(v, axis=-1).astype(float) for s, v in arrays.items()}


def fitted_horizon(geo, pts, h, delay, params):
    g = geo.field

    def build(splits, cutoff):
        def cat(f):
            return np.concatenate([f(s) for s in splits])

        return fit(
            cat(lambda s: pts[s][:, h]),
            cat(lambda s: geo.segment[s]["y"][:, h]),
            cat(lambda s: geo.segment[s]["issue"]),
            cat(lambda s: geo.segment[s]["unit"]),
            cat(lambda s: geo.segment[s]["due"][:, h]),
            cat(lambda s: g.bits[s][delay][:, h]),
            cutoff,
            g.unit_kw,
            params,
        )

    return dict(history=build(["B2"], geo.b3_start), deployment=build(["B2", "B3"], g.cutoff))


def scenarios(geo, h, delay, hist, now):
    g = geo.field
    b3 = geo.segment["B3"]
    truth = b3["y"][:, h]
    finite = np.isfinite(hist).all(axis=1) & np.isfinite(truth) & (b3["due"][:, h] <= g.cutoff)
    pits = S.pit(hist, truth)
    out = np.full((len(g.schedule), 51), np.nan)
    bit = np.full(len(out), -1, np.int8)
    support = np.zeros(len(out), np.int32)
    for members, indices in g.groups.items():
        ticks = np.asarray(indices)
        ticks = ticks[g.row_ok[ticks]]
        cur_rows = g.rows[np.ix_(ticks, members)]
        usable = np.isfinite(now[cur_rows, 0]).all(axis=1)
        ticks, cur_rows = ticks[usable], cur_rows[usable]
        origins = geo.candidates[members]
        rows = geo.rows[np.ix_(origins, members)]
        origins = origins[finite[rows].all(axis=1)][-128:]
        if len(origins) < 20 or not len(ticks):
            continue
        rows = geo.rows[np.ix_(origins, members)]
        power = hist[rows, 6].mean(axis=1) / g.unit_kw
        edges = np.unique(np.quantile(power, [1 / 3, 2 / 3]))
        bins = np.searchsorted(edges, power, side="right")
        target = np.searchsorted(edges, now[cur_rows, 6].mean(axis=1) / g.unit_kw, side="right")
        bit[ticks] = S.field_bit(g.bits[g.split][delay][:, h], cur_rows)
        support[ticks] = len(origins)
        for k in np.unique(target):
            keep = bins == k
            if not keep.any():
                keep[:] = True
            ranks = S.scenario_ranks(
                pits[rows[keep]], geo.utc[origins[keep]], np.ones(keep.sum()) / keep.sum()
            )
            ix = target == k
            out[ticks[ix]] = S.scenario_sums(now[cur_rows[ix]], ranks)
    # Ordered per-unit PIT tuples + UTC row grid fully determine template selection for any roster.
    template_digest = S.parent.key_hash(geo.utc, geo.rows, finite, pits, hist[:, 6])
    return out, bit, support, template_digest


def issue(g, h, values):
    """Maintain one independent alpha per arm; queue only a reference to the future observation."""
    f = S.Feedback()
    f.alpha = np.full(len(ARMS), 0.1)
    bounds = np.full((len(g.schedule), len(ARMS), 2, 2), np.nan)
    common = np.isfinite(values[:, :, 0]).all(axis=1)
    for i, t in enumerate(g.schedule):
        f.mature(t, g.y[:, h])
        if not common[i]:
            continue
        for j, dist in enumerate(values[i]):
            bounds[i, j, 0] = S.interval(dist, 0.1)
            bounds[i, j, 1] = S.interval(dist, f.alpha[j])
        intervals = bounds[i]
        S.require(
            np.isfinite(intervals).all() and (intervals[..., 0] <= intervals[..., 1]).all(),
            "Invalid interval",
        )
        f.enqueue(g.due[i, h], t, intervals[:, 1], i)
    return bounds, f.consumed


def replay(root, allowed, geo, phase, cell, params, frozen=None):
    g = geo.field
    pts = pair_points(root, allowed, geo, phase, cell)
    bounds = np.full((len(g.schedule), 4, len(ARMS), 2, 2), np.nan)
    bits = np.full(bounds.shape[:2], -1, np.int8)
    support = np.zeros(bounds.shape[:3], np.int32)
    models, feedback, templates = [], [], []
    d = cell[-1]
    for h in range(4):
        model = frozen["models"][h] if frozen is not None else fitted_horizon(geo, pts, h, d, params)
        models.append(model)
        distributions, ids = [], []
        for j, arm in enumerate(ARMS):
            q = []
            for s, role in (("B3", "history"), (g.split, "deployment")):
                q.append(
                    curves(
                        model[role], arm, pts[s][:, h], geo.segment[s]["unit"], g.bits[s][d][:, h], g.unit_kw
                    )
                )
            values, regime, support[:, h, j], key = scenarios(geo, h, d, *q)
            distributions.append(values)
            bits[:, h] = regime
            ids.append(key)
        if frozen is not None:
            S.require(ids == frozen["templates"][h], "Frozen B3 templates differ")
        templates.append(ids)
        bounds[:, h], n = issue(g, h, np.stack(distributions, axis=1))
        feedback.append(n)
    return dict(bounds=bounds, bit=bits, support=support, feedback=np.array(feedback)), dict(
        models=models, templates=templates
    )


def metric(bounds, y, capacity):
    lo, hi = bounds[..., 0], bounds[..., 1]
    width = hi - lo
    score = width + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return np.stack([score / capacity, (lo <= y) & (y <= hi), width / capacity, score, width], axis=-1)


def cells(axes, smoke):
    seeds = axes["seeds"][:1] if smoke else axes["seeds"]
    delays = [x for x in axes["delays_h"] if not smoke or x in (6, 15)]
    return list(product(axes["backbones"], seeds, delays))


def choose(evaluate, record):
    p = Params()
    values = {p: evaluate(p)}
    for knob, grid in (("shrinkage_m", [15, 30, 60]), ("gate_lambda", [10, 30, 60])):
        m = values[p]
        if m is None:
            return Params(), values
        if all(m["is"][j] - m["is"][0] > TOL and hygiene(m["error"][0], m["error"][j]) for j in (1, 2)):
            break
        options = [Params(**{**vars(p), knob: k}) for k in grid]
        record(p, knob, options, m)
        for option in options:
            if option not in values:
                values[option] = evaluate(option)
        eligible = [
            q
            for q in options
            if values[q] is not None
            and m["is"][0] - values[q]["is"][0] > TOL
            and values[q]["error"][0] <= m["error"][0] + TOL
            and values[q]["fraction"] >= m["fraction"] - TOL
        ]
        if eligible:
            best = min(values[q]["is"][0] for q in eligible)
            p = max((q for q in eligible if values[q]["is"][0] <= best + TOL), key=lambda q: getattr(q, knob))
    return p, values


def hygiene(error, control):
    return error <= max(control, 0.015) + TOL


def inference(timeline, pooled, valid, bootstrap):
    """Keep all comparisons paired by reusing the parent's exact deterministic draws."""
    reports, primary = {}, []
    for j, control in enumerate(COMPARATORS[1:], 1):
        # Parent routine takes both controls around a central candidate. Use two identical controls.
        rows = pooled[:, :, :, [j, 0, j], :2]
        report = {}
        for key, day in (("days7", True), ("issues8", False)):
            ci = S.paired_bootstrap(timeline, rows, valid, bootstrap, day)
            report[key] = (
                None
                if ci is None
                else dict(valid_draws=ci["valid_draws"], bounds=np.asarray(ci["bounds"])[:, :, 0, :].tolist())
            )
        outcomes = []
        for b in range(pooled.shape[2]):
            if not valid.any():
                outcomes.append(None)
                continue
            means = pooled[valid].mean(axis=0)[b]
            guard = hygiene(abs(means[0, 1] - 0.9), abs(means[j, 1] - 0.9))
            ci = report["days7"]
            if not guard:
                outcomes.append(False)
            elif ci is None or ci["valid_draws"] < 1950:
                outcomes.append(None)
            else:
                outcomes.append(bool(ci["bounds"][0][b][0] > 0))
        report["pass_by_backbone"] = outcomes
        reports[control] = report
        if j in (1, 2):
            primary.extend(outcomes)
    flag = False if False in primary else (None if None in primary else True)
    return reports, flag
