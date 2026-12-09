"""Vintage-aware bids and paired settlement statistics on an announced farm roster."""
import numpy as np


def vintage(versions, at):
    eligible = [pub for pub in versions if pub < at]
    return versions[max(eligible)] if eligible else None


def history(issue, prices, spec):
    n = len(issue)
    tau = np.full(n, np.nan)
    count = np.zeros(n, dtype=int)
    # Intersect once. Unknown publication times were bound to actual retrieval time at ingestion.
    keys = np.array(sorted(prices["sp"].keys() & prices["mid"].keys()), dtype=np.int64)
    if not len(keys):
        return tau, count
    min_publication = min(min(v) for kind in prices.values() for v in kind.values())
    for i, now in enumerate(issue):
        if now <= min_publication:
            continue
        left, right = keys.searchsorted([now - spec["history_days"] * 86400, now - 1800 + 1])
        pos = neg = 0.
        for t in keys[left:right]:
            sp = vintage(prices["sp"][t], now)
            mid = vintage(prices["mid"][t], now)
            if sp is not None and mid is not None:
                diff = mid - sp
                pos += max(diff, 0.)
                neg += max(-diff, 0.)
                count[i] += 1
        if count[i] >= spec["minimum_periods"] and pos + neg > 0:
            tau[i] = pos / (pos + neg)
    return tau, count


def events(issue, valid, horizon, prices):
    rows, half = np.nonzero(np.broadcast_to(valid[:, None], (len(issue), 2)))
    start = issue[rows] + (horizon - 1) * 3600 + half * 1800
    before = issue[rows] < start - 3600
    rows, start = rows[before], start[before]
    mask = np.array([s in prices["mid"] and s in prices["sp"] for s in start], dtype=bool)
    rows, start = rows[mask], start[mask]
    def final(kind):
        return np.array([prices[kind][s][max(prices[kind][s])] for s in start], dtype=float)
    return rows, start, final("mid"), final("sp"), dict(original=int(valid.sum()), before_gate=int(before.sum()),
                                                       missing_price=int((~mask).sum()), priced=len(rows))


def bids(forecasts, tau):
    point = forecasts[..., 0]
    other = np.where(tau[:, None] > .5, forecasts[..., 2],
                     np.where(tau[:, None] < .5, forecasts[..., 1], point))
    return np.column_stack((point, other)) * .0005


def weights(clock, rule, daily, total):
    if daily:
        groups = clock // 86400
        inverse = groups - groups[0]
        size = int(inverse[-1]) + 1
        block, minimum = rule["day_block"], rule["min_days"]
    else:
        groups, inverse = np.unique(clock, return_inverse=True)
        size = len(groups)
        block, minimum = rule["issue_block"], rule["min_issues"]
    if len(np.unique(inverse)) < minimum:
        return
    rng = np.random.default_rng(rule["seed"])
    chunks = (size + block - 1) // block
    for offset in range(0, total, 24):
        starts = rng.integers(size, size=(min(24, total - offset), chunks))
        sampled = ((starts[..., None] + np.arange(block)) % size).reshape(len(starts), -1)[:, :size]
        yield np.stack([np.bincount(ix, minlength=size)[inverse] for ix in sampled])


def measures(e, mid, sp, q, w):
    ic = (e[:, None] - q) * (mid - sp)[:, None]
    net = q * mid[:, None] + (e[:, None] - q) * sp[:, None]
    energy = w @ e
    use = (energy > 0) & (w.sum(axis=1) > 0)
    w, energy = w[use], energy[use]
    cvar = np.empty((len(w), q.shape[1]))
    tail_size = w.sum(axis=1) * .05
    for a in range(q.shape[1]):
        order = np.argsort(-ic[:, a], kind="stable")
        sorted_w = w[:, order]
        prev = np.cumsum(sorted_w, axis=1) - sorted_w
        take = np.clip(tail_size[:, None] - prev, 0, sorted_w)
        cvar[:, a] = (take @ ic[order, a]) / tail_size
    return np.stack([(w @ net) / energy[:, None], (w @ ic) / energy[:, None], cvar], axis=-1)


def difference(m):
    delta = m[:, [1, 3]] - m[:, [0, 2]]
    delta[..., 1:] *= -1
    return delta


def summarize(clock, e, mid, sp, q, rule):
    if not len(e) or e.sum() <= 0:
        return {"events": len(e), "status": "INSUFFICIENT"}
    m = measures(e, mid, sp, q, np.ones((1, len(e))))
    row = dict(events=len(e), energy_MWh=float(e.sum()), means=m[0].tolist(),
               paired=difference(m)[0].tolist(), status="SCORED")
    for name, daily in (("days7", True), ("issues8", False)):
        draws = [difference(measures(e, mid, sp, q, w)) for w in weights(clock, rule, daily, rule["replicates"])]
        draws = np.concatenate(draws) if draws else []
        row[name] = dict(draws=len(draws), ci=np.quantile(draws, [.025,.975], axis=0).tolist()
                         if len(draws) >= .975 * rule["replicates"] else None)
    ci = row["days7"]["ci"]
    row["net_verdict"] = (["INSUFFICIENT"] * 2 if ci is None else
                          ["POSITIVE" if lo[0] > 0 else "ADVERSE" if hi[0] < 0 else "CROSSES_ZERO"
                           for lo, hi in zip(ci[0], ci[1])])
    return row
