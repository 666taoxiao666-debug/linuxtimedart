"""latency-voi-v1 Step 1 helpers: pure numpy (no LightGBM / torch), unit tested locally.

Author: Claude (2026-12-03).  Protocol: configs/latency_voi_step1_protocol.json (v1, LF SHA256 pinned in the runner).
Everything that decides which rows a model may see (paths, folds, maturity, scaling, delayed GFS cycles, routing,
quantile banks, block bootstrap, Step 2 gate) lives here so that it can be tested without the training stack.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np

HOUR = 3_600_000_000_000                      # nanoseconds
DELAYS = (6, 9, 12, 15, 18)
STATES = ('S_D', 'S_Cc')
QUANTILES = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
FRACTIONS = (0.0, 0.4, 0.6, 0.8, 1.0)
TAIL_FRACTION = 0.9
MIN_ISSUES = 40
LEADS = np.array([3, 6, 9, 12, 15, 18])
OFFSETS = np.arange(-5, 8)                    # current-cycle offsets t-5 .. t+7 (prepare_g1_batches.nwp_input)
TARGET_BITS = slice(19, 23)                   # const[28] mask columns of offsets +1..+4 (I0C validity columns 20..23)
LOCAL = list(range(8)) + [49]
UPSTREAM = list(range(8, 20))
GFS = list(range(20, 49))
INFO = {'L0': LOCAL, 'LU': LOCAL + UPSTREAM, 'LG': LOCAL + GFS, 'LUG': list(range(50))}
STATION = slice(8, 19)                        # 11 station channels of the 21-column physical row
FLAG = 19                                     # row-level station missing bit
POWER = 20                                    # power column of the physical row (x50 channel 49)
FORBIDDEN_TOKENS = {'test', 'tests', 'testing', 'sealed', 'holdout'}
FORBIDDEN_YEARS = re.compile(r'kelmarsh_2022|penmanshiel_2021|hot_202[45]', re.I)


# ----------------------------------------------------------------------------- identity / paths
def sha(data):
    return hashlib.sha256(data).hexdigest()


def text_sha(data):
    """Checked-in JSON: SHA256 of UTF-8 bytes with CRLF normalized to LF (protocol pins.sha256_text)."""
    return sha(data.replace(b'\r\n', b'\n'))


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def lock_protocol(path, cli_sha, pinned):
    """Compare the CLI digest and the normalized protocol text with the reviewed Git blob before any input."""
    if cli_sha != pinned:
        raise ValueError('CLI protocol SHA256 differs from the reviewed pin')
    data = Path(path).read_bytes()
    if text_sha(data) != pinned:
        raise ValueError('Protocol text differs from the reviewed Git blob')
    return json.loads(data)


def forbidden_part(part):
    tokens = set(re.split(r'[._\-]', part.lower()))
    return bool(tokens & FORBIDDEN_TOKENS) or bool(FORBIDDEN_YEARS.search(part))


def exact_path(root, relative, allowed=None):
    """Open only an explicitly constructed development name below `root`: no absolute paths, no '..', no
    test/sealed/holdout component, no test-year name anywhere, no symlink or junction redirect."""
    if not isinstance(relative, str) or '\\' in relative:
        raise ValueError(f'Relative names must be POSIX strings: {relative!r}')
    rel = Path(relative)
    if allowed is not None and relative not in allowed:
        raise ValueError(f'Name outside the explicit allow list: {relative}')
    if rel.is_absolute() or '..' in rel.parts or any(forbidden_part(p) for p in rel.parts):
        raise ValueError(f'Forbidden or redirected path: {relative}')
    base = Path(root).resolve()
    path = base / rel
    if path.resolve() != path:
        raise ValueError(f'Redirected path: {path}')
    return path


def pinned_json(path, expected):
    data = Path(path).read_bytes()
    if text_sha(data) != expected:
        raise ValueError(f'Document SHA256 mismatch: {path}')
    return json.loads(data)


def verified(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f'Artifact SHA256 mismatch: {path}')
    return Path(path)


def key_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def key_bytes(issue, turbines, truth):
    """run_x2.key_bytes on the three arrays of a cohort."""
    return {k: sha(np.ascontiguousarray(v).tobytes()) for k, v in
            (('issue', issue), ('turbines', turbines), ('truth', truth))}


# ----------------------------------------------------------------------------- calendar / folds / maturity
def period(times, bounds):
    """Hour-end labels inside [lo, hi) after shifting back one hour (run_x2.period)."""
    t = np.asarray(times).astype('datetime64[ns]') - np.timedelta64(1, 'h')
    return (t >= np.datetime64(bounds[0])) & (t < np.datetime64(bounds[1]))


def split_masks(times, v1, v2):
    m1, m2 = period(times, v1).all(1), period(times, v2).all(1)
    if (m1 & m2).any() or not m1.any() or not m2.any():
        raise ValueError('V1/V2 must be disjoint and non-empty')
    return m1, m2


def check_keys(issue, times):
    issue, times = np.asarray(issue, np.int64), np.asarray(times, np.int64)
    if issue.ndim != 1 or times.shape != (len(issue), 4) or np.any(issue % HOUR):
        raise ValueError('Issue/target axes malformed')
    if not np.array_equal(times, issue[:, None] + np.arange(1, 5) * HOUR):
        raise ValueError('Target end timestamps differ from h=1..4')


def availability(times):
    """Conservative label availability: hour-end target time + 1 h (protocol fit.preprocessing)."""
    return np.asarray(times, np.int64) + HOUR


def mature(times, at):
    """All four labels of a window available by issue `at`."""
    return availability(times)[:, -1] <= at


def tail_split(issue, times, keep):
    """Last 10% of the prefix's unique issues (first tail index floor(.9 n)) for early stopping only; fit windows
    whose labels are not available by the first tail issue are purged."""
    issue = np.asarray(issue, np.int64)
    uniq = np.unique(issue[keep])
    if len(uniq) < 10:
        raise ValueError('Prefix too short for a train tail')
    start = int(uniq[int(np.floor(TAIL_FRACTION * len(uniq)))])
    tail = keep & (issue >= start)
    fit = keep & (issue < start) & mature(times, start)
    return fit, tail, start


def train_split(issue, times, first_forecast):
    keep = np.ones(len(issue), bool)
    fit, tail, start = tail_split(issue, times, keep)
    tail &= mature(times, first_forecast)
    if not tail.any():
        raise ValueError('No mature early-stopping windows before the first V1 forecast')
    return dict(fit=fit, tail=tail, tail_start=start, purged=int((keep & ~fit & ~tail).sum()))


def oof_folds(issue, times, fractions=FRACTIONS):
    """Expanding folds on the sorted unique train issues: B_k = [u[floor(f_k n)], u[floor(f_{k+1} n)]).
    B1..B3 are forecast from all earlier blocks; prefix windows must be mature by the first forecast issue."""
    issue = np.asarray(issue, np.int64)
    uniq = np.unique(issue)
    n = len(uniq)
    cuts = [int(np.floor(f * n)) for f in fractions]
    if cuts[0] != 0 or cuts[-1] != n or any(b <= a for a, b in zip(cuts, cuts[1:])):
        raise ValueError('Degenerate fold edges')
    block = np.searchsorted(uniq[cuts[1:-1]], issue, side='right')      # 0..3
    folds = []
    for k in (1, 2, 3):
        start = int(uniq[cuts[k]])
        end = int(uniq[cuts[k + 1]]) if cuts[k + 1] < n else None
        holdout = block == k
        if end is not None:
            holdout &= times[:, -1] <= end      # hour-end labels may equal the right boundary
        before = issue < start
        prefix = before & mature(times, start)
        fit, tail, tail_start = tail_split(issue, times, prefix)
        if np.any(availability(times)[fit | tail][:, -1] > start) or np.any(issue[fit | tail] >= start):
            raise AssertionError('Prefix label leaks into the forecast block')
        folds.append(dict(fold=k, start=start, end=end, holdout=holdout, fit=fit, tail=tail, tail_start=tail_start,
                          purged_boundary=int((before & ~prefix).sum()),
                          purged_tail=int((prefix & ~fit & ~tail).sum())))
    return block, folds


def mix_table(train_issue, delays, seed=2024):
    """PCG64(seed) uniform over the delays on the sorted unique train issues; one immutable table per farm."""
    uniq = np.unique(np.asarray(train_issue, np.int64))
    rng = np.random.Generator(np.random.PCG64(seed))
    return uniq, np.asarray(delays, np.int64)[rng.integers(0, len(delays), len(uniq))]


def lookup_delay(issue, table_issue, table_delay):
    pos = np.searchsorted(table_issue, issue)
    if np.any(pos >= len(table_issue)) or not np.array_equal(table_issue[np.minimum(pos, len(table_issue) - 1)], issue):
        raise ValueError('Issue missing from the mix assignment table')
    return table_delay[pos]


# ----------------------------------------------------------------------------- HoT construction windows
def reconstruct_works(examples, boundary_examples):
    """Each unit's (first, end) from its recorded construction examples: the unique pair of candidate issue
    timestamps whose complete prepare_hot_dev.boundary_examples(first, end) list equals the record."""
    import pandas as pd
    out = {}
    for unit, recorded in examples.items():
        candidates = sorted({pd.Timestamp(e['issue']) for e in recorded})
        matches = [(a, b) for a in candidates for b in candidates
                   if a < b and a == a.normalize() and b == b.normalize() and boundary_examples(a, b) == recorded]
        if len(matches) != 1:
            raise ValueError(f'{unit}: construction window not uniquely recoverable ({len(matches)} matches)')
        out[unit] = matches[0]
    return out


def available_cycle_ns(issue_ns):
    """prepare_g1_batches.available_cycle (6 h release) on ns timestamps, returned in ns."""
    h = np.asarray(issue_ns, np.int64) // HOUR
    return ((h - 6) // 6 * 6) * HOUR


# ----------------------------------------------------------------------------- delayed GFS (physical hourly tables)
def interpolate_leads(values, requested):
    """Copy of prepare_g1_batches.interpolate_leads (that module imports torch); d6 binding re-checks it."""
    q = np.asarray(requested, dtype=float)
    v = np.asarray(values, dtype=float)
    if v.shape[0] != 6:
        raise ValueError('Exactly six registered leads required')
    valid = np.isfinite(q) & (q >= 3) & (q <= 18)
    safe = np.where(valid, q, 3)
    left = np.clip(np.searchsorted(LEADS, safe, side='right') - 1, 0, 5)
    right = np.minimum(left + 1, 5)
    right = np.where(safe == LEADS[left], left, right)
    a, b = v[left], v[right]
    weight = (safe - LEADS[left]) / np.maximum(1, LEADS[right] - LEADS[left])
    while weight.ndim < a.ndim:
        weight = weight[..., None]
    mask = np.isfinite(a) & np.isfinite(b)
    mask &= valid.reshape(valid.shape + (1,) * (a.ndim - valid.ndim))
    out = np.where(mask, a + weight * (b - a), 0)
    lo = float(LEADS[left[valid]].min()) if valid.any() else None
    hi = float(LEADS[right[valid]].max()) if valid.any() else None
    return out, mask.astype(np.float32), (lo, hi)


def cycle_key(cycle_hour):
    return str(np.datetime64(int(cycle_hour), 'h')).replace('-', '').replace('T', '')


def hours_int(hours):
    return np.asarray(hours, dtype='datetime64[h]').astype(np.int64)


def delayed_tables(hours, reader, delay, cutoff, last_issue):
    """Physical hourly GFS state at a release delay for every hour of the axis: cycle floor_6h(t-d), leads 3..18,
    natural gaps kept.  A cycle whose 18 h container reaches `cutoff` is never requested; a cycle later than the last
    authorized issue raises (never load a future cycle)."""
    h = hours_int(hours)
    cycles = (h - int(delay)) // 6 * 6
    age = h - cycles
    H = len(h)
    hist = np.full(H, np.nan)
    current = np.zeros((H, 13))
    masks = np.zeros((H, 13), np.float32)
    ok = np.zeros(H)
    limit, last = hours_int(cutoff).item(), hours_int(last_issue).item()
    reads = []
    for c in np.unique(cycles):
        if c + 18 >= limit:
            continue
        if c > last:
            raise ValueError('Requested a cycle after the last authorized issue')
        values = reader(int(c))
        if values is None:
            continue
        values = np.asarray(values, dtype=float)
        rows = np.flatnonzero(cycles == c)
        a = age[rows].astype(float)
        hv, hm, lead_h = interpolate_leads(values[:, :1], a)
        hist[rows] = np.where(hm[:, 0] > 0, hv[:, 0], np.nan)
        cv, cm, lead_c = interpolate_leads(values[:, :1], a[:, None] + OFFSETS[None, :])
        current[rows], masks[rows] = cv[..., 0], cm[..., 0]
        ok[rows] = float(np.isfinite(values).all())
        reads += [r for r in (lead_h, lead_c) if r[0] is not None]
    if reads and (min(r[0] for r in reads) < 3 or max(r[1] for r in reads) > 18):
        raise ValueError('GFS read outside [3, 18] h')
    return dict(hist=hist, current=current, masks=masks, age=age.astype(float), ok=ok)


def structural(age):
    """Availability implied by the age alone: [H,13] current offsets (lead=age+offset) and [H] history (lead=age)."""
    lead = np.asarray(age, float)[:, None] + OFFSETS[None, :]
    return (lead >= 3) & (lead <= 18), (np.asarray(age) >= 3) & (np.asarray(age) <= 18)


def match_tables(own, other):
    """`own` restricted to the structure of `other` at the same hour (run_x5.match_coverage on hourly tables):
    values and bits zeroed together; history removed where `other` has no admissible history lead; own age,
    own cycle-missing flag and own natural gaps kept.  Applied per hour, i.e. to each historical step's own cycle
    and to the issue-hour cycle that columns 21..48 broadcast."""
    fc, hs = structural(other['age'])
    out = dict(own)
    out['current'] = np.where(fc, own['current'], 0)
    out['masks'] = np.where(fc, own['masks'], 0).astype(np.float32)
    out['hist'] = np.where(hs, own['hist'], np.nan)
    return out


def gfs_scale(tables, vid, hour):
    """Prefix-only GFS speed mean/scale (prepare_hourly: nanmean / max(nanstd, 1e-3) of the history value) over the
    unique (variant, issue hour) pairs of the fit windows."""
    pairs = np.unique(np.column_stack([vid, hour]), axis=0)
    vals = np.array([tables[v]['hist'][j] for v, j in pairs])
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        raise ValueError('No prefix GFS history values')
    return float(vals.mean()), max(float(vals.std()), 1e-3)


def standardize_tables(tables, mean, scale):
    """[V,H] history and [V,H,28] issue constants exactly as prepare_g1_batches.nwp_input builds them."""
    hist, const = [], []
    for t in tables:
        hist.append(np.where(np.isfinite(t['hist']), (t['hist'] - mean) / scale, 0))
        fc = np.where(t['masks'] > 0, (t['current'] - mean) / scale, 0)
        const.append(np.column_stack([fc, t['masks'], t['age'], 1 - t['ok']]))
    return np.stack(hist).astype(np.float32), np.stack(const).astype(np.float32)


def assemble_gfs(hist, const, hidx, vid):
    """x50 columns 20..48 for all 24 steps: column 20 is each historical hour's own delayed cycle, 21..48 the issue
    hour's block broadcast over the history."""
    hidx, vid = np.asarray(hidx), np.asarray(vid)
    h = hist[vid[:, None], hidx]
    c = const[vid, hidx[:, -1]]
    return np.concatenate([h[..., None], np.broadcast_to(c[:, None, :], (len(c), hidx.shape[1], 28))], -1)


def binding_check(frozen, rebuilt):
    """d6@6 against the frozen 24x50 pack: masks / age / missing flag exact, values within 1e-5."""
    exact = list(range(14, 29))                   # 13 masks, age, cycle-missing inside the 29-block
    values = [0] + list(range(1, 14))
    if not np.array_equal(frozen[..., exact], rebuilt[..., exact]):
        raise ValueError('d6 masks/age/missing flag differ from the frozen pack')
    diff = float(np.abs(frozen[..., values].astype(float) - rebuilt[..., values].astype(float)).max())
    if not diff <= 1e-5:
        raise ValueError(f'd6 GFS values differ from the frozen pack ({diff})')
    return diff


# ----------------------------------------------------------------------------- fold-local scaling
def decode_rows(x, mean, scale):
    """Frozen 21-channel standardized rows -> physical; the row-level station bit marks the whole station vector
    missing (protocol: G1 has only that bit), so those values become NaN and only a prefix fill can enter."""
    rows = np.asarray(x, float) * np.asarray(scale) + np.asarray(mean)
    flag = rows[:, FLAG] > 0.5
    rows[:, FLAG] = flag
    rows[flag, STATION] = np.nan
    return rows.astype(np.float32)


def fill_station(r, fill):
    """Column-wise prefix fill of missing station values (prepare_g1_batches.fit_h_scaler / train_g2b.common_packs);
    G1 rows carry only the row-level bit, so decode_rows already made their whole station vector missing."""
    st = r[:, STATION]
    r[:, STATION] = np.where(np.isfinite(st), st, fill)
    return r


def fit_scaler(rows, fit_rows):
    """Fill, mean and scale from the prefix fit rows only."""
    r = np.asarray(rows[fit_rows], float)
    if not len(r):
        raise ValueError('Empty prefix')
    with np.errstate(all='ignore'):
        fill = np.nanmean(r[:, STATION], axis=0)
    if not np.isfinite(fill).all():
        raise ValueError('No prefix data for a station feature')
    r = fill_station(r, fill)
    mean, scale = r.mean(0), r.std(0)
    scale = np.where(scale == 0, 1.0, scale)
    if not (np.isfinite(mean).all() and np.isfinite(scale).all()):
        raise ValueError('Invalid prefix scaler')
    return dict(fill=fill, mean=mean, scale=scale)


def apply_scaler(rows, scaler):
    """All physical rows with the prefix transform.  Rows outside every window (HoT hourly gaps) may stay NaN; each
    consumer checks finiteness on the rows it gathers (tree_matrix, runner row_ok)."""
    r = fill_station(np.array(rows, dtype=np.float64), scaler['fill'])
    return ((r - scaler['mean']) / scaler['scale']).astype(np.float32)


def last_step_x50(std_rows, idx, hist, const, hidx, vid):
    last = std_rows[np.asarray(idx)[:, -1]]
    gfs = np.concatenate([hist[vid, hidx[:, -1]][:, None], const[vid, hidx[:, -1]]], 1)
    return np.concatenate([last[:, :20], gfs, last[:, 20:21]], 1)


def tree_matrix(std_rows, idx, hist, const, hidx, vid, info, turbines, retrofit=None):
    """run_x2.tree_matrix on the rebuilt x50 without materializing it: last-step info columns, 24 power steps,
    24 steps of channel 0, HoT retrofit flag, categorical turbine id last."""
    idx = np.asarray(idx)
    parts = [last_step_x50(std_rows, idx, hist, const, hidx, vid)[:, INFO[info]],
             std_rows[:, POWER][idx], std_rows[:, 0][idx]]
    if retrofit is not None:
        parts.append(np.asarray(retrofit).reshape(-1, 1))
    parts.append(np.asarray(turbines).reshape(-1, 1))
    out = np.concatenate(parts, 1).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite tree inputs')
    return out


def info_mask(info):
    m = np.zeros(50, np.float32)
    m[INFO[info]] = 1
    return m


# ----------------------------------------------------------------------------- routing / roster
def target_bits(const, hidx, vid):
    """As-of input-known target bits m[d,h] (offsets +1..+4 of the delayed issue cycle)."""
    return const[np.asarray(vid), np.asarray(hidx)[:, -1]][:, TARGET_BITS] > 0


def route(lug, lu, bits):
    return np.where(bits, lug, lu)


def scoring_units(issue, turbines, units):
    """Retrospective unit membership on labeled evaluation keys, for scoring only."""
    uniq, inv = np.unique(issue, return_inverse=True)
    col = np.searchsorted(units, turbines)
    out = np.zeros((len(uniq), len(units)), bool)
    out[inv, col] = True
    return uniq, out


# ----------------------------------------------------------------------------- marginals
def marginal_quantiles(point, turbine, bank, cutoff, levels=QUANTILES, min_issues=MIN_ISSUES):
    """point [n,4] kW; bank: dict(residual [N,4], turbine [N], issue [N], available [N,4]).  Residuals usable only if
    available by `cutoff` (the first issue of the forecast segment).  Own turbine needs >= min_issues distinct issues,
    else the farm cell pooled over turbines, else missing.  source: 0 own, 1 pooled, 2 missing."""
    point = np.asarray(point, float)
    n = len(point)
    q = np.full((n, 4, len(levels)), np.nan)
    source = np.full((n, 4), 2, np.int8)
    for h in range(4):
        ok = np.isfinite(bank['residual'][:, h]) & (bank['available'][:, h] <= cutoff)
        pooled = None
        if len(np.unique(bank['issue'][ok])) >= min_issues:
            pooled = np.quantile(bank['residual'][ok, h], levels)
        for t in np.unique(turbine):
            rows = turbine == t
            sel = ok & (bank['turbine'] == t)
            if len(np.unique(bank['issue'][sel])) >= min_issues:
                qt, s = np.quantile(bank['residual'][sel, h], levels), 0
            elif pooled is not None:
                qt, s = pooled, 1
            else:
                continue
            q[rows, h] = point[rows, h, None] + qt[None, :]
            source[rows, h] = s
    finite = np.isfinite(q).all(-1)
    if np.any(np.diff(q[finite], axis=-1) < 0):
        raise ValueError('Quantiles are not monotone')
    return q, source


# ----------------------------------------------------------------------------- decomposition / bootstrap / gate
def grid(issue, turbines, values):
    """[n,4] window values -> [issue, unit, h] with NaN for absent units (never a zero)."""
    origins, oi = np.unique(issue, return_inverse=True)
    units, ui = np.unique(turbines, return_inverse=True)
    out = np.full((len(origins), len(units), 4), np.nan)
    out[oi, ui] = values
    return origins, out


def cells(errors):
    """Per (issue, h): [E, D, C, Q=E^2, |E|] with m >= 2 observed turbines, else NaN (Step 0 definitions)."""
    present = np.isfinite(errors)
    total = np.nansum(errors, axis=1)
    diag = np.nansum(errors ** 2, axis=1)
    square = total ** 2
    values = np.stack((total, diag, square - diag, square, np.abs(total)), axis=-1)
    values[present.sum(axis=1) < 2] = np.nan
    return values


E_, D_, C_, Q_, A_ = range(5)


def block_sums(rows, bins, length, block, replicates, seed):
    """Circular moving blocks over `length` bins (empty bins included); returns sampled column sums."""
    totals = np.zeros((length, rows.shape[1]))
    np.add.at(totals, bins, rows)
    starts = np.arange(length)

    def circular(size):
        return sum(totals[(starts + o) % length] for o in range(size))
    full, tail = divmod(length, block)
    rng = np.random.default_rng(seed)
    out = circular(block)[rng.integers(length, size=(replicates, full))].sum(axis=1)
    if tail:
        out += circular(tail)[rng.integers(length, size=replicates)]
    return out


CONTRAST_NAMES = ('amplify_C', 'reduce_C', 'reduce_abs_E', 'reduce_E2')
SHARE_NAMES = ('share_rise', 'amplification_excess', 'reduction_excess')


def share_metrics(m):
    """m columns: C_a, Q_a, C_b, Q_b, C_u, Q_u (means).  Returns values and validity of R1-S1 shares."""
    Ca, Qa, Cb, Qb, Cu, Qu = (m[..., i] for i in range(6))
    with np.errstate(divide='ignore', invalid='ignore'):
        sa, sb = Ca / Qa, Cb / Qb
        vals = np.stack([sa - sb, (Ca - Cb) / (Qa - Qb) - sb, (Ca - Cu) / (Qa - Qu) - sa], -1)
    valid = np.stack([(Qa > 0) & (Qb > 0), (Qa - Qb > 0) & (Qb > 0), (Qa - Qu > 0) & (Qa > 0)], -1)
    return vals, valid, np.stack([Qa - Qb, Qa - Qu], -1)


def contrast(low, high, origins, boot):
    """low/high = (LG, LUG) cell arrays [issue, h, 5] already seed- and delay-averaged.  a = high LG, b = low LG,
    u = high LUG.  Absolute effects and R1-S1 shares, ratios rebuilt inside every block draw."""
    lg0, _ = low
    lg, lug = high
    effects = np.stack((lg[..., C_] - lg0[..., C_], lg[..., C_] - lug[..., C_],
                        lg[..., A_] - lug[..., A_], lg[..., Q_] - lug[..., Q_]), -1)
    raw = np.stack((lg[..., C_], lg[..., Q_], lg0[..., C_], lg0[..., Q_], lug[..., C_], lug[..., Q_]), -1)
    keep = np.isfinite(effects).all(-1) & np.isfinite(raw).all(-1)
    both = np.where(keep[..., None], np.concatenate([effects, raw], -1), 0)
    rows = np.column_stack([both.sum(axis=1), keep.sum(axis=1)])
    total = rows.sum(0)
    out = dict(cells=int(total[-1]), passes=None, share_passes={k: None for k in SHARE_NAMES})
    if not total[-1]:
        return out
    means = total[:-1] / total[-1]
    shares, valid, _ = share_metrics(means[4:])
    out['mean'] = dict(zip(CONTRAST_NAMES, means[:4].tolist()))
    out['raw_mean'] = dict(zip(('C_a', 'Q_a', 'C_b', 'Q_b', 'C_u', 'Q_u'), means[4:].tolist()))
    out['shares'] = {k: (float(v) if ok else None) for k, v, ok in zip(SHARE_NAMES, shares, valid)}
    per_h = {}
    for h in range(4):
        k = keep[:, h]
        if k.any():
            per_h[f'h{h + 1}'] = dict(zip(CONTRAST_NAMES, effects[k, h].mean(0).tolist()), cells=int(k.sum()))
    out['per_h'] = per_h
    if boot is None:                              # per-seed point estimates only
        return out
    days = origins // (24 * HOUR)
    schemes = (('ci95_7day', 'primary_days', True, 'min_populated_days'),
               ('ci95_8issue', 'sensitivity_issues', False, 'min_issues'))
    for key, size_key, calendar, min_key in schemes:
        block = boot[size_key]
        if calendar:
            bins = (days - days.min()).astype(int)
            length = int(bins.max()) + 1
        else:
            bins, length = np.arange(len(origins)), len(origins)
        if len(np.unique(bins[rows[:, -1] > 0])) < boot[min_key]:
            out[key] = None
            continue
        draws = block_sums(rows, bins, length, block, boot['replicates'], boot['seed'])
        good = draws[:, -1] > 0
        m = draws[good, :-1] / draws[good, -1:]
        lo, hi = boot['ci']
        ci = {k: np.quantile(m[:, i], [lo, hi]).tolist() for i, k in enumerate(CONTRAST_NAMES)}
        svals, svalid, dq = share_metrics(m[:, 4:])
        dq_lb = np.quantile(dq, lo, axis=0)
        need_dq = {'share_rise': True, 'amplification_excess': dq_lb[0] > 0, 'reduction_excess': dq_lb[1] > 0}
        shares_ci = {}
        for i, k in enumerate(SHARE_NAMES):
            n_valid = int(svalid[:, i].sum())
            ok = bool(need_dq[k]) and n_valid >= boot['min_valid_draws']
            shares_ci[k] = dict(valid_draws=n_valid, delta_Q_lower_positive=bool(need_dq[k]),
                                ci=np.quantile(svals[svalid[:, i], i], [lo, hi]).tolist() if ok else None)
        ci['shares'] = shares_ci
        out[key] = ci
        if calendar:
            out['passes'] = bool(all(ci[k][0] > 0 for k in CONTRAST_NAMES[:3]))
            out['share_passes'] = {k: (None if shares_ci[k]['ci'] is None else bool(shares_ci[k]['ci'][0] > 0))
                                   for k in SHARE_NAMES}
    return out


def step2_gate(table, backbones, min_farms=2):
    """table[backbone][farm] = dict(truncation=bool|None, delay=bool|None, templates=bool|None) on V2.
    Both backbones must pass both contrasts and have complete templates on the same >= min_farms farms."""
    farms = sorted({f for b in backbones for f in table.get(b, {})})
    state = {}
    for f in farms:
        rows = [table.get(b, {}).get(f, {}) for b in backbones]
        effects = [row.get(k) for row in rows for k in ('truncation', 'delay')]
        if any(x is False for x in effects):
            state[f] = False
        elif all(x is True for x in effects) and all(row.get('templates') is True for row in rows):
            state[f] = True
        else:
            state[f] = None
    passed = [f for f in farms if state[f] is True]
    open_ = [f for f in farms if state[f] is None]
    if len(passed) >= min_farms:
        verdict = True
    elif len(passed) + len(open_) >= min_farms:
        verdict = None
    else:
        verdict = False
    return dict(passing_farms=passed, undecided_farms=open_, enter_step2=verdict)


# ----------------------------------------------------------------------------- atomic shards / budget
def jsonable(x):
    """numpy scalars/arrays -> Python; non-finite floats -> None (reported as not estimable, never as a number)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(jsonable(data), indent=2, allow_nan=False, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def write_once_json(path, data):
    """Deterministic run-level files: create atomically, or verify identical content on resume."""
    path = Path(path)
    canonical = json.loads(json.dumps(jsonable(data), allow_nan=False, sort_keys=True))
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != canonical:
            raise ValueError(f'Existing {path.name} differs from this run (resume needs identical inputs)')
        return
    atomic_json(path, canonical)


def save_npy(path, array):
    path = Path(path)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}.npy')
    np.save(tmp, array)
    os.replace(tmp, path)
    return file_sha(path)


class Shards:
    """Atomic shard directories: written under <name>.partial, closed by shard.json, renamed in one step.  A shard is
    reused only if its identity (protocol, code, inputs, spec) equals the current one and every file hash checks."""

    def __init__(self, root, identity):
        self.root = Path(root)
        self.identity = json.loads(json.dumps(jsonable(identity), sort_keys=True))

    def path(self, rel):
        return self.root / rel

    def done(self, rel):
        final = self.path(rel)
        record = final / 'shard.json'
        if not record.exists():
            if final.exists():
                raise ValueError(f'Shard without completion record: {rel}')
            return None
        info = json.loads(record.read_text(encoding='utf-8'))
        if info.get('identity') != self.identity:
            raise ValueError(f'Shard {rel} was produced by a different protocol/code/input identity')
        for name, digest in info['files'].items():
            if file_sha(final / name) != digest:
                raise ValueError(f'Shard file changed: {rel}/{name}')
        return info

    def commit(self, rel, writer, meta=None):
        final = self.path(rel)
        partial = final.with_name(final.name + '.partial')
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True)
        extra = writer(partial) or {}
        files = {p.name: file_sha(p) for p in sorted(partial.iterdir()) if p.is_file()}
        info = dict(identity=self.identity, files=files, meta=meta or {}, **extra)
        atomic_json(partial / 'shard.json', info)
        os.replace(partial, final)
        return info


def projection(first_seconds, first_units, done_seconds, remaining_units, budget_seconds):
    """Linear extrapolation from the first formal shard (units = train windows of a fit)."""
    projected = done_seconds + first_seconds / max(first_units, 1) * remaining_units
    return dict(projected_seconds=float(projected), budget_seconds=float(budget_seconds),
                over=bool(projected > budget_seconds))
