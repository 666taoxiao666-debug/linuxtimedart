"""I0: read-only screening of three innovation directions on the development data (no model is trained).

Author: Claude (2026-11-30).  User split: Claude writes the code, Codex reviews, Antigravity launches.
Plan: docs/STAGE_PLAN.md stage I0 (finalized f2f796e) and the I0-0 receipt output/i0/inventory/receipt.json (d5d2c73);
protocol: configs/i0_protocol.json (its SHA-256 is passed on the command line).

Modes (each writes a FRESH <base>/<mode> or <base>/smoke_<mode>; failed.json on any error; no retries):
  uv      GFS u10 / v10 at the three farm centres from the accepted development cycles (needs xarray: gfs_g0 python).
  B       I0-B (G-1): B-dir (GFS direction vs persistence on the h = 4 GFS change stratum) and B-wake (entering minus
          leaving residual S; observed and GFS layers; rot90 and shuffled-layout controls); chain level per farm -> k.
  C       I0-C (G-2): per-horizon routing on the partial-coverage windows against four zero-training rules, and
          D-conditioned 90 % intervals against (h, m, power quintile) intervals; decided separately.
  A       I0-A (#10): visibility mode per farm and the event-window error share U_E (fixed-delay replay).
  report  results.json and SUMMARY.md of the three independent criteria (no combined score).
Chains (scripts/launch_i0.sh): i0smoke (every mode with --smoke) must complete before i0run (formal modes).

Data: train / V1 / V2 only, through run_wjb.dev_only + run_wjb.load_dev (X2 part A cohort checks); GFS cycles with
cycle + 18 h < 2024-01-01 and cycle < the farm's development end; alarm replay uses the development-only sources
identified in receipt item 5. References: X2 part A (0f24875, seed 2024), X5 (e01cc6b).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import math
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import run_x1 as x1  # noqa: E402  (numpy-only at import time)

digest, read, checked = x1.digest, x1.read, x1.checked
PROTOCOL = ROOT / 'configs/i0_protocol.json'
LEADS = np.array([3., 6., 9., 12., 15., 18.])          # prepare_g1_batches.LEADS
OFFSETS = np.arange(-5, 8)                               # x50 columns 21..33: current cycle at t0-5 .. t0+7
HORIZONS = np.arange(1, 5)
NS_PER_HOUR = 3600 * 10 ** 9
EARTH_RADIUS_M = 6371008.8


class OverBudget(RuntimeError):
    """A mode passed stop_factor x its CPU budget: recorded as over budget (plan line 28), never rerun."""


# ============================================================================ small helpers
def plain(value):
    """JSON-safe copy: numpy scalars / arrays to Python, NaN and inf to None."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def save(path, value):
    x1.save(path, plain(value))


def finite(x):
    return x is not None and math.isfinite(float(x))


def as_ns(values):
    """int64 nanoseconds since 1970 of datetime64 values (any unit) or int64 nanoseconds."""
    return np.asarray(values).astype('datetime64[ns]').astype(np.int64)


def hours_of(values):
    """int64 hours since 1970 of datetime64 values or int64 nanoseconds; whole hours required."""
    ns = as_ns(values)
    if (ns % NS_PER_HOUR).any():
        raise ValueError('Issue times must be whole hours')
    return ns // NS_PER_HOUR


def hour_stamp(text):
    return int(np.datetime64(text, 'h').astype(np.int64))


def ns_stamp(text):
    return int(np.datetime64(text, 'ns').astype(np.int64))


def key_hour(key):
    return hour_stamp(f'{key[:4]}-{key[4:6]}-{key[6:8]}T{key[8:10]}')


def delayed_cycle(hours, delay):
    """run_x5.delayed_cycle on int64 hours: the latest 6-hourly cycle C with C + delay <= t."""
    return (np.asarray(hours, np.int64) - int(delay)) // 6 * 6


def first_issues(issue, count):
    """Rows whose issue time is among the first `count` unique issue times."""
    ns = as_ns(issue)
    u = np.unique(ns)
    return ns <= u[min(int(count), len(u)) - 1]


# ============================================================================ circular statistics
def wrap180(x):
    return (np.asarray(x, float) + 180.0) % 360.0 - 180.0


def circ_abs(a, b):
    """Circular absolute difference in degrees, in [0, 180]; NaN propagates."""
    return np.abs(wrap180(np.asarray(a, float) - np.asarray(b, float)))


def uv_direction(u, v):
    """Meteorological from-direction (deg, north = 0, clockwise) of a wind vector (u to the east, v to the north)."""
    return np.degrees(np.arctan2(-np.asarray(u, float), -np.asarray(v, float))) % 360.0


def circ_mean(deg, axis=None):
    """Circular mean in degrees ignoring NaN; NaN where no finite value."""
    r = np.radians(np.asarray(deg, float))
    ok = np.isfinite(r)
    s = np.where(ok, np.sin(np.where(ok, r, 0)), 0).sum(axis)
    c = np.where(ok, np.cos(np.where(ok, r, 0)), 0).sum(axis)
    n = ok.sum(axis)
    return np.where(n > 0, np.degrees(np.arctan2(s, c)) % 360.0, np.nan)


# ============================================================================ GFS lead interpolation and store
def lead_interp(nodes, leads):
    """Row-wise prepare_g1_batches.interpolate_leads: nodes [n, 6, k] at LEADS (NaN = missing), leads [n, m] ->
    (values [n, m, k], mask [n, m]).  Leads outside [3, 18] h are never read; an exact node reads one step."""
    nodes, q = np.asarray(nodes, float), np.asarray(leads, float)
    if nodes.ndim != 3 or nodes.shape[1] != 6 or q.ndim != 2 or q.shape[0] != nodes.shape[0]:
        raise ValueError('nodes [n, 6, k] and leads [n, m] required')
    valid = np.isfinite(q) & (q >= 3) & (q <= 18)
    safe = np.where(valid, q, 3.0)
    left = np.clip(np.searchsorted(LEADS, safe, side='right') - 1, 0, 5)
    right = np.minimum(left + 1, 5)
    right = np.where(safe == LEADS[left], left, right)
    w = (safe - LEADS[left]) / np.maximum(1, LEADS[right] - LEADS[left])
    rows = np.arange(len(q))[:, None]
    a, b = nodes[rows, left], nodes[rows, right]
    mask = np.isfinite(a).all(-1) & np.isfinite(b).all(-1) & valid
    out = np.where(mask[..., None], a + w[..., None] * (b - a), 0.0)
    return out, mask


class UVStore:
    """GFS u10 / v10 at one farm centre: sorted cycles (int64 hours) and lead nodes [n, 6, 2]."""

    def __init__(self, cycles, uv):
        cycles, uv = np.asarray(cycles, np.int64), np.asarray(uv, float)
        if uv.shape != (len(cycles), 6, 2) or len(np.unique(cycles)) != len(cycles):
            raise ValueError('UV store: unique cycles and [n, 6, 2] nodes required')
        order = np.argsort(cycles)
        self.cycles, self.uv = cycles[order], uv[order]

    def nodes(self, cycles):
        cycles = np.asarray(cycles, np.int64)
        if not len(self.cycles):
            return np.full(cycles.shape + (6, 2), np.nan), np.zeros(cycles.shape, bool)
        i = np.clip(np.searchsorted(self.cycles, cycles), 0, len(self.cycles) - 1)
        found = self.cycles[i] == cycles
        return np.where(found[..., None, None], self.uv[i], np.nan), found

    def at(self, hours, delay, offsets):
        """u / v at t + offset from the cycle published `delay` hours before t (lead = age + offset)."""
        hours = np.asarray(hours, np.int64)
        cycle = delayed_cycle(hours, delay)
        age = hours - cycle
        nodes, found = self.nodes(cycle)
        uv, mask = lead_interp(nodes, age[:, None] + np.asarray(offsets)[None, :])
        return dict(cycle=cycle, age=age, nodes=nodes, found=found, uv=uv, mask=mask)


def gfs_direction(store, hours, delay, offsets):
    """GFS from-direction [n, m] (u and v interpolated in lead first, then the direction); NaN where not valid."""
    r = store.at(hours, delay, offsets)
    return np.where(r['mask'], uv_direction(r['uv'][..., 0], r['uv'][..., 1]), np.nan)


def expected_block(store, hours, mean, scale, delay):
    """x50[:, -1, 20:49] of prepare_g1_batches.nwp_input rebuilt from u / v: speed = |(u, v)| at the lead nodes, then
    lead interpolation, standardised (history at lead = age; 13 current offsets; their masks; age; 1 - cycle_ok)."""
    r = store.at(hours, delay, OFFSETS)
    speed = np.hypot(r['nodes'][..., 0], r['nodes'][..., 1])[..., None]
    cur, mask = lead_interp(speed, r['age'][:, None] + OFFSETS[None, :])
    hist, hmask = lead_interp(speed, r['age'][:, None])
    ok = r['found'] & np.isfinite(r['nodes']).all((1, 2))
    block = np.zeros((len(hours), 29))
    block[:, 0] = np.where(hmask[:, 0], (hist[:, 0, 0] - mean) / scale, 0)
    block[:, 1:14] = np.where(mask, (cur[..., 0] - mean) / scale, 0)
    block[:, 14:27] = mask
    block[:, 27] = r['age']
    block[:, 28] = 1 - ok
    return block


def bind_block(frozen, issue_hours, store, mean, scale, delay, tol):
    """Every window: rebuilt masks, age and cycle flag equal the frozen x50 exactly, values within `tol` (standardised).
    This binds the u / v store (centre, cycles, leads) to the frozen GFS input of X2 LUG; any difference stops."""
    uh, inv = np.unique(issue_hours, return_inverse=True)
    exp = expected_block(store, uh, mean, scale, delay)[inv]
    frozen = np.asarray(frozen, float)
    exact_bad = (exp[:, 14:29] != frozen[:, 14:29]).any(1)
    value_diff = np.abs(exp[:, :14] - frozen[:, :14]).max(1) if len(frozen) else np.zeros(0)
    audit = dict(windows=int(len(frozen)), issues=int(len(uh)), mask_age_flag_mismatch=int(exact_bad.sum()),
                 max_abs_value_diff=float(value_diff.max()) if len(frozen) else 0.0,
                 valid_target_fraction=float(frozen[:, 20:24].mean()) if len(frozen) else None)
    if exact_bad.any() or not (value_diff <= tol).all():
        raise ValueError(f'GFS u/v store does not reproduce the frozen x50 GFS block: {audit}')
    return audit


# ============================================================================ static tables and geometry
def static_table(data_root, farm, protocol):
    """Pinned turbine table: pack ids, positions (local metres about the turbine centroid), rotor diameters."""
    import pandas as pd
    cfg, cols = protocol['static'][farm], protocol['static']['columns']
    df = pd.read_csv(checked(Path(data_root) / cfg['path'], cfg['sha256']))
    centre_all = [float(pd.to_numeric(df[cols[k]], errors='coerce').mean()) for k in ('lat', 'lon')]
    number = df[cfg['id_column']].astype(str).str.strip().str.extract(cfg['id_pattern'])[0]
    df, number = df[number.notna()], number[number.notna()].astype(int).to_numpy()
    if len(df) != cfg['n_turbines'] or len(np.unique(number)) != len(number):
        raise ValueError(f'{farm}: static table does not hold {cfg["n_turbines"]} unique turbines')
    ids = number if cfg['pack_id'] == 'number' else np.argsort(np.argsort(number))
    lat, lon, rotor = (df[cols[k]].astype(float).to_numpy() for k in ('lat', 'lon', 'rotor'))
    if not (np.isfinite(lat).all() and np.isfinite(lon).all() and (rotor > 0).all()):
        raise ValueError(f'{farm}: incomplete static geometry')
    lat0, lon0 = lat.mean(), lon.mean()
    xy = np.column_stack([EARTH_RADIUS_M * np.radians(lon - lon0) * np.cos(np.radians(lat0)),
                          EARTH_RADIUS_M * np.radians(lat - lat0)])
    station = (df[cfg['station_column']].astype(int).to_numpy() if cfg.get('station_column') else None)
    return dict(ids=np.asarray(ids, np.int64), number=number, lat=lat, lon=lon, rotor=rotor, xy=xy - xy.mean(0),
                station=station, centre_all_rows=centre_all, path=cfg['path'], sha256=cfg['sha256'])


def static_index(ids, turbines):
    """Row of each pack turbine id in the static table (error if absent)."""
    ids, t = np.asarray(ids), np.asarray(turbines).astype(np.int64)
    order = np.argsort(ids)
    pos = np.clip(np.searchsorted(ids[order], t), 0, len(ids) - 1)
    if not np.array_equal(ids[order][pos], t):
        raise ValueError('Turbine outside the static table')
    return order[pos]


def pair_tables(xy, rotor, max_rotor_diameters):
    """bearing[i, j]: direction from turbine i to turbine j (deg, north = 0); weight[i, j] = 1 / distance in rotor
    diameters of the upstream turbine j when 0 < distance <= max, else 0."""
    dx = xy[None, :, 0] - xy[:, None, 0]
    dy = xy[None, :, 1] - xy[:, None, 1]
    bearing = np.degrees(np.arctan2(dx, dy)) % 360.0
    dd = np.hypot(dx, dy) / np.asarray(rotor, float)[None, :]
    weight = np.where((dd > 0) & (dd <= max_rotor_diameters), 1.0 / np.where(dd > 0, dd, 1.0), 0.0)
    return bearing, weight


def exposure(ti, theta, bearing, weight, half_width):
    """Geometric wake exposure of turbine ti for from-directions theta [n, m]: the 1 / distance-weighted count of
    upstream turbines inside +-half_width of theta (NaN where theta is NaN)."""
    theta = np.asarray(theta, float)
    b, w = bearing[ti], weight[ti]
    inside = circ_abs(b[:, None, :], theta[..., None]) <= half_width
    return np.where(np.isfinite(theta), (w[:, None, :] * inside).sum(-1), np.nan)


def geometries(static, cfg, n_perm):
    """[(name, bearing, weight)]: true layout, layout rotated by rotation_deg about the centroid, and n_perm layouts
    with positions (and rotor diameters) shuffled across turbines (rng seed permutation_seed)."""
    xy, rotor, maxd = static['xy'], static['rotor'], cfg['max_distance_rotor_diameters']
    a = np.radians(cfg['rotation_deg'])
    rot = xy @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    out = [('true',) + pair_tables(xy, rotor, maxd), ('rot90',) + pair_tables(rot, rotor, maxd)]
    rng = np.random.default_rng(cfg['permutation_seed'])
    for k in range(n_perm):
        p = rng.permutation(len(rotor))
        out.append((f'perm{k:02d}',) + pair_tables(xy[p], rotor[p], maxd))
    return out


# ============================================================================ statistics
def block_ci(values, st, counts=None):
    """Issue-time moving-block bootstrap (utils.paired_forecast_statistics.moving_block_bootstrap_ratio, as X5) of
    sum(values) / sum(counts); values in issue-time order, one cluster per issue."""
    v = np.asarray(values, float)
    c = np.ones_like(v) if counts is None else np.asarray(counts, float)
    est = float(v.sum() / c.sum()) if len(v) and c.sum() > 0 else None
    if len(v) < 2:
        return dict(estimate=est, ci95_low=None, ci95_high=None, clusters=int(len(v)))
    from utils.paired_forecast_statistics import moving_block_bootstrap_ratio
    r = moving_block_bootstrap_ratio(v, c, block_length=st['block_length'], replicates=st['replicates'], seed=st['seed'])
    return dict(estimate=r['mean_gain_kw'], ci95_low=r['ci95_low_kw'], ci95_high=r['ci95_high_kw'],
                clusters=int(len(v)), block_length=r['block_length_time_points'], replicates=r['replicates'],
                seed=r['seed'])


def chain_level(steps):
    """Steps in chain order ('pass' / 'not_detected' / 'not_estimable') -> (level, stop status or None)."""
    level = 0
    for s in steps:
        if s != 'pass':
            return level, s
        level += 1
    return level, None


def b_conclusion(levels, arms):
    """Plan lines 62-70: k = the largest k with >= 2 farms at chain level >= k; not-estimable precedence (R2-B2):
    if passes + not-estimable farms at level k + 1 reach 2, the conclusion is 'level k + 1 not estimable' (arms still
    follow k); a valid negative result only when k = 0 and B-dir passes + B-dir not-estimable < 2."""
    k = max([kk for kk in range(1, 4) if sum(lv >= kk for lv, _ in levels.values()) >= 2] or [0])
    out = dict(k=k, arms=arms[str(k)], levels={f: dict(level=lv, stop=s) for f, (lv, s) in levels.items()})
    if k < 3:
        nxt = k + 1
        passed = sum(lv >= nxt for lv, _ in levels.values())
        ne = sum(lv < nxt and s == 'not_estimable' for lv, s in levels.values())
        out.update(next_level=nxt, next_pass=passed, next_not_estimable=ne, next_level_not_estimable=passed + ne >= 2)
    dir_pass = sum(lv >= 1 for lv, _ in levels.values())
    dir_ne = sum(lv == 0 and s == 'not_estimable' for lv, s in levels.values())
    out['valid_negative'] = bool(k == 0 and dir_pass + dir_ne < 2)
    if out['valid_negative']:
        text = 'valid negative: GFS direction not detected better than persistence on the pre-set h = 4 change stratum'
    elif out.get('next_level_not_estimable'):
        text = f'level {k + 1} not estimable; arms follow k = {k}'
    else:
        text = f'k = {k}' + ('; G-1 stops' if k == 0 else '')
    out['text'] = text
    return out


# ============================================================================ run bookkeeping
def run_dir(base, mode, smoke):
    return Path(base) / (('smoke_' if smoke else '') + mode)


def git_identity():
    try:
        commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, dirty


def check_protocol(protocol):
    """Pins (wjb protocol, I0-0 receipt) and split / cohort identity with the wjb and X2 protocols."""
    for pin in protocol['pins'].values():
        checked(ROOT / pin['path'], pin['sha256'])
    wjb = read(ROOT / protocol['pins']['wjb_protocol']['path'])
    if protocol['splits'] != wjb['splits'] or protocol['splits'] != read(ROOT / 'configs/x2_protocol.json')['splits']:
        raise ValueError('I0 splits differ from the wjb / X2 splits')
    if protocol['references']['x2_cohorts'] != wjb['references']['x2_cohorts']:
        raise ValueError('I0 cohort references differ from wjb')


def start_run(args, mode):
    """Protocol SHA, pins, clean worktree; formal modes need a completed smoke report of this commit, script and
    protocol; fresh output directory."""
    checked(PROTOCOL, args.protocol_sha256)
    protocol = read(PROTOCOL)
    check_protocol(protocol)
    commit, dirty = git_identity()
    if not args.allow_dirty and (commit is None or dirty):
        raise ValueError('Run from a clean worktree of the reviewed commit')
    if not args.smoke:
        smoke = run_dir(args.base, 'report', True)
        done = read(smoke / 'completed.json') if (smoke / 'completed.json').exists() else {}
        launch = read(smoke / 'launch.json') if (smoke / 'launch.json').exists() else {}
        if (done.get('status') != 'COMPLETED' or not done.get('smoke_passed') or launch.get('commit') != commit
                or not launch.get('smoke') or launch.get('script_sha256') != digest(__file__)
                or launch.get('protocol_sha256') != args.protocol_sha256 or (smoke / 'failed.json').exists()):
            raise ValueError('Formal I0 modes need a passed smoke chain (smoke_report) of this commit')
        checked(smoke / 'results.json', done['results_sha256'])
    out = run_dir(args.base, mode, args.smoke)
    out.mkdir(parents=True, exist_ok=False)
    (out / '.gitignore').write_text('*.npy\n*.npz\n', encoding='utf-8')
    save(out / 'launch.json', dict(mode=mode, smoke=bool(args.smoke), commit=commit, script_sha256=digest(__file__),
         protocol_sha256=args.protocol_sha256, python=sys.executable, pid=os.getpid(),
         started_utc=dt.datetime.now(dt.timezone.utc).isoformat(), args={k: str(v) for k, v in vars(args).items()}))
    return out, protocol


def beat(out, message):
    save(Path(out) / 'heartbeat.json', dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(), message=message))
    print('[I0]', message, flush=True)


class Clock:
    """Wall clock of one mode; past stop_factor x budget it raises OverBudget at the next checkpoint."""

    def __init__(self, protocol, mode):
        b = protocol['budget_minutes']
        self.limit = 60.0 * b[mode] * b['stop_factor'] if mode in b else math.inf
        self.mode, self.t0 = mode, time.monotonic()

    def minutes(self):
        return (time.monotonic() - self.t0) / 60.0

    def check(self, out, where):
        beat(out, f'{self.mode}: {where} ({self.minutes():.1f} min)')
        if 60.0 * self.minutes() > self.limit:
            raise OverBudget(f'{self.mode}: {self.minutes():.1f} min > {self.limit / 60:.0f} min at {where}')


class Store:
    """npz arrays under the run directory with their SHA-256 (relative path -> sha)."""

    def __init__(self, root):
        self.root, self.registry = Path(root), {}

    def put(self, rel, **arrays):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{k: np.asarray(v) for k, v in arrays.items()})
        self.registry[rel] = digest(path)
        return path


def finish(out, store, results, clock):
    results['minutes'] = clock.minutes()
    save(out / 'results.json', results)
    save(out / 'registry.json', store.registry)
    save(out / 'completed.json', dict(status='COMPLETED', registry_sha256=digest(out / 'registry.json'),
                                      results_sha256=digest(out / 'results.json')))


def fail(out, exc):
    save(Path(out) / 'failed.json', dict(type=type(exc).__name__, message=str(exc), retry=False,
                                         utc=dt.datetime.now(dt.timezone.utc).isoformat()))


def upstream(args, mode):
    """A finished I0 mode of the same commit, script, protocol and smoke flag: dict(status=completed / failed /
    over_budget / missing, ...)."""
    root = run_dir(args.base, mode, args.smoke)
    if not (root / 'launch.json').exists():
        return dict(status='missing', root=root)
    me, other = read(run_dir(args.base, args.mode, args.smoke) / 'launch.json'), read(root / 'launch.json')
    for key in ('commit', 'script_sha256', 'protocol_sha256', 'smoke'):
        if me[key] != other[key]:
            raise ValueError(f'{mode}: launch identity differs ({key})')
    if other.get('mode') != mode:
        raise ValueError(f'{mode}: launch mode differs')
    if (root / 'failed.json').exists():
        f = read(root / 'failed.json')
        return dict(status='over_budget' if f.get('type') == 'OverBudget' else 'failed', message=f.get('message'),
                    root=root)
    done = read(root / 'completed.json') if (root / 'completed.json').exists() else {}
    if done.get('status') != 'COMPLETED':
        return dict(status='incomplete', root=root)
    return dict(status='completed', root=root, registry=read(checked(root / 'registry.json', done['registry_sha256'])),
                results=read(checked(root / 'results.json', done['results_sha256'])))


def stats_cfg(protocol, smoke):
    return protocol['statistics_smoke' if smoke else 'statistics']


def load_scaler(args, farm, protocol):
    """x50 channel scaler (21 entries) and the GFS speed standardisation of the farm's frozen preparation."""
    cfg = protocol['scaler'][farm]
    meta = read(checked(ROOT / cfg['path'], cfg['sha256']))
    if cfg.get('server_copy') and read(Path(args.logs) / cfg['server_copy']) != meta:
        raise ValueError(f'{farm}: server fit statistics differ from the pinned copy')
    sc = meta[cfg['key']] if cfg['key'] else meta
    mean, scale = np.asarray(sc['mean'], float), np.asarray(sc['scale'], float)
    if mean.shape != (21,) or scale.shape != (21,):
        raise ValueError(f'{farm}: unexpected scaler length')
    return dict(mean=mean, scale=scale, nwp_mean=float(meta['nwp_mean']), nwp_scale=float(meta['nwp_scale']))


def x2_predictions(refs, x2, farm, packs, arm, splits):
    """X2 part A predictions (seed 2024) after checking the X2 key files against the development windows."""
    out = {}
    for s in splits:
        if x2.key_bytes(refs.x2.keys(farm, s)) != x2.key_bytes(packs[s]):
            raise ValueError(f'{farm} {s}: X2 part A keys differ from the development windows')
        p = np.asarray(refs.x2.preds(farm, arm, s, seeds=[refs.seed])[0], np.float64)
        if p.shape != packs[s]['truth'].shape or not np.isfinite(p).all():
            raise ValueError(f'{farm} {s}: X2 {arm} predictions misaligned or nonfinite')
        out[s] = p
    return out


# ============================================================================ mode uv (gfs_g0 python)
def farm_centre(data_root, farm, protocol):
    c = protocol['gfs']['centres'][farm]
    if 'latitude' in c:
        return [float(c['latitude']), float(c['longitude'])]
    return static_table(data_root, farm, protocol)['centre_all_rows']


def uv_spans(protocol, farm, smoke):
    """Cycle windows [lo, hi) in hours read for a farm (formal: all development cycles)."""
    if not smoke:
        return [(-(2 ** 62), 2 ** 62)]
    s = protocol['smoke']['uv_span_days']
    v1, v2 = (hour_stamp(protocol['splits'][farm][k][0]) for k in ('V1', 'V2'))
    return [(v1 - 24 * s['before_V1'], v1 + 24 * s['after_V1']), (v2 - 24 * s['before_V2'], v2 + 24 * s['after_V2'])]


def uv_job(job):
    """One accepted cycle: byte identity, coordinate identity (as PointForecasts.get), then u10 and v10 bilinear at
    the points separately -> [6, p, 2]."""
    import xarray as xr
    from scripts import prepare_g1_batches as g1
    key, path, size, sha, points, cutoff_text = job
    path = Path(path)
    if path.stat().st_size != size or digest(path) != sha:
        raise ValueError('GFS file changed since acceptance: ' + key)
    c, cutoff = np.datetime64(key_hour(key), 'h'), np.datetime64(cutoff_text, 'h')
    with xr.open_dataset(path, cache=False, decode_timedelta=True) as ds:
        valid = ds.valid_time.values
        steps = ds.step.values / np.timedelta64(1, 'h')
        if (np.isnat(valid).any() or np.any(valid >= cutoff) or not np.array_equal(steps, g1.LEADS)
                or not np.array_equal(valid, c + g1.LEADS.astype('timedelta64[h]'))):
            raise ValueError('GFS coordinate identity changed: ' + key)
        uv = np.stack([g1.bilinear(ds[n].transpose('step', 'latitude', 'longitude').values, ds.latitude.values,
                                   ds.longitude.values, np.asarray(points, float)) for n in ('u10', 'v10')], -1)
    if uv.shape != (6, len(points), 2) or not np.isfinite(uv).all():
        raise ValueError('Accepted GFS cycle has nonfinite or misshaped wind: ' + key)
    return key, uv


def mode_uv(args, protocol, out, clock):
    import importlib.util
    if importlib.util.find_spec('xarray') is None:
        raise RuntimeError('uv mode needs xarray: run it with protocol gfs.python')
    from scripts import prepare_g1_batches as g1
    g, data_root, farms = protocol['gfs'], Path(args.data_root), protocol['farms']
    cutoff = hour_stamp(g['cutoff'])
    centres = {f: farm_centre(data_root, f, protocol) for f in farms}
    stores, ident = [], {}
    for s in g['stores']:
        audit = checked(ROOT / s['audit'], s['audit_sha256'])
        acceptance = read(checked(ROOT / s['acceptance'], s['acceptance_sha256']))
        stores.append(g1.PointForecasts(data_root, [centres[f] for f in farms], audit, acceptance))
        ident[s['audit']], ident[s['acceptance']] = s['audit_sha256'], s['acceptance_sha256']
    for i in range(len(stores)):
        for j in range(i + 1, len(stores)):
            if stores[i].years & stores[j].years:
                raise ValueError('Overlapping acceptance years')
    spans = {f: uv_spans(protocol, f, args.smoke) for f in farms}
    dev_end = {f: hour_stamp(protocol['dev_end'][f]) for f in farms}
    first = {f: hour_stamp(g['first_cycle'][f]) if f in g.get('first_cycle', {}) else -(2 ** 62) for f in farms}
    jobs, plan, refused = [], {}, 0
    for st in stores:
        for key in sorted(st.accepted):
            c = key_hour(key)
            if c + 18 >= cutoff:
                refused += 1
                continue
            use = [f for f in farms if first[f] <= c < dev_end[f] and any(lo <= c < hi for lo, hi in spans[f])]
            if not use:
                continue
            rec = st.records[key]
            path = data_root / g['root'] / key[:4] / f'gfs_{key}_cropped.nc'
            plan[key] = use
            jobs.append((key, str(path), int(rec['bytes']), rec['sha256'], [centres[f] for f in use], g['cutoff']))
    beat(out, f'uv: {len(jobs)} accepted cycles to read ({refused} refused by the cutoff)')
    got = {f: {} for f in farms}
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(max_workers=args.workers)
        results = pool.map(uv_job, jobs, chunksize=16)
    else:
        pool, results = None, map(uv_job, jobs)
    try:
        for i, (key, uv) in enumerate(results):
            for j, f in enumerate(plan[key]):
                got[f][key] = uv[:, j]
            if i % 1000 == 999:
                clock.check(out, f'{i + 1}/{len(jobs)} cycles')
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    store, res = Store(out), dict(centres=centres, inputs=ident, refused_by_cutoff=refused, farms={})
    for f in farms:
        keys = sorted(got[f])
        cycles = np.array([key_hour(k) for k in keys], np.int64)
        uv = np.stack([got[f][k] for k in keys]) if keys else np.zeros((0, 6, 2))
        store.put(f'{f}_uv.npz', cycles=cycles, uv=uv, centre=np.asarray(centres[f]))
        res['farms'][f] = dict(cycles=len(keys), first=keys[0] if keys else None, last=keys[-1] if keys else None,
                               dev_end=protocol['dev_end'][f], spans_hours=spans[f] if args.smoke else 'all')
    finish(out, store, res, clock)


def load_uv(run, farm):
    rel = f'{farm}_uv.npz'
    with np.load(checked(run['root'] / rel, run['registry'][rel]), allow_pickle=False) as z:
        return UVStore(z['cycles'], z['uv'])


# ============================================================================ mode B (I0-B, G-1)
def direction_table(packs, tindex, n_turbines, scaler, cfg):
    """Turbine-hour nacelle directions from the x50 history (channels 2 / 3 de-standardised) of every window of
    train / V1 / V2; overlapping windows must agree.  -> dict(h0, theta [H, n], train [H, n], audit)."""
    ch, tol = cfg['direction_channels'], cfg['unit_circle']
    parts = []
    for split, p in packs.items():
        ih = hours_of(p['issue'])
        hrs = ih[:, None] + np.arange(-23, 1)[None, :]
        ti = np.broadcast_to(tindex(p['turbines'])[:, None], hrs.shape)
        s = p['x50'][:, :, ch['sin']].astype(float) * scaler['scale'][ch['sin']] + scaler['mean'][ch['sin']]
        c = p['x50'][:, :, ch['cos']].astype(float) * scaler['scale'][ch['cos']] + scaler['mean'][ch['cos']]
        parts.append((split, ti.ravel(), hrs.ravel(), s.ravel(), c.ravel()))
    h0 = min(int(p[2].min()) for p in parts)
    H = max(int(p[2].max()) for p in parts) - h0 + 1
    key = np.concatenate([p[1] * H + (p[2] - h0) for p in parts])
    s, c = np.concatenate([p[3] for p in parts]), np.concatenate([p[4] for p in parts])
    order = np.argsort(key, kind='stable')
    key, s, c = key[order], s[order], c[order]
    first = np.r_[True, key[1:] != key[:-1]]
    grp = np.cumsum(first) - 1
    dup = float(max(np.abs(s - s[first][grp]).max(), np.abs(c - c[first][grp]).max())) if len(key) else 0.0
    if dup > cfg['duplicate_tolerance']:
        raise ValueError(f'Nacelle direction differs across overlapping windows ({dup})')
    uk, s, c = key[first], s[first], c[first]
    r = np.hypot(s, c)
    unit = float(np.mean(np.abs(r - 1) <= tol['tolerance'])) if len(r) else 0.0
    if unit < tol['min_fraction']:
        raise ValueError(f'x50 channels {ch} are not unit sin / cos pairs ({unit:.4f} within tolerance)')
    theta = np.full((H, n_turbines), np.nan)
    theta[uk % H, uk // H] = np.where(r > 1e-6, np.degrees(np.arctan2(s, c)) % 360.0, np.nan)
    train = np.zeros((H, n_turbines), bool)
    if 'train' in packs:
        tr = next(p for p in parts if p[0] == 'train')
        train[tr[2] - h0, tr[1]] = True
    return dict(h0=h0, theta=theta, train=train,
                audit=dict(turbine_hours=int(len(uk)), window_steps=int(len(order)), max_duplicate_diff=dup,
                           unit_circle_fraction=unit, hours=int(H)))


class Hourly:
    """Dense hourly series from hour h0; at() returns NaN outside."""

    def __init__(self, h0, values):
        self.h0, self.values = int(h0), np.asarray(values, float)

    def at(self, hours):
        hours = np.asarray(hours, np.int64)
        i = hours - self.h0
        ok = (i >= 0) & (i < len(self.values))
        out = np.full(hours.shape, np.nan)
        out[ok] = self.values[i[ok]]
        return out


def farm_direction(corrected, min_fraction, n_registered):
    """Circular mean over the turbines present when at least min_fraction of the registered turbines are present."""
    count = np.isfinite(corrected).sum(1)
    theta = circ_mean(corrected, axis=1)
    return np.where(count >= math.ceil(min_fraction * n_registered - 1e-9), theta, np.nan)


def b_dir(theta_t, theta_th, gfs_th, cfg, st):
    """GFS vs persistence circular absolute error of theta_obs(t + h) on the GFS change stratum
    |theta_GFS(t + h) - theta_obs(t)| >= threshold (pre-known at t); the gate is h = gate_horizon."""
    rec = dict(stratum=[], all=[])
    for j in range(4):
        base = np.isfinite(theta_t) & np.isfinite(gfs_th[:, j]) & np.isfinite(theta_th[:, j])
        strat = base & (circ_abs(gfs_th[:, j], theta_t) >= cfg['change_threshold_deg'])
        for name, sel in (('stratum', strat), ('all', base)):
            eg = circ_abs(gfs_th[sel, j], theta_th[sel, j])
            ep = circ_abs(theta_t[sel], theta_th[sel, j])
            ci = block_ci(eg - ep, st)
            rec[name].append(dict(h=j + 1, issues=int(sel.sum()), gfs_error_deg=float(eg.mean()) if len(eg) else None,
                                  persistence_error_deg=float(ep.mean()) if len(ep) else None,
                                  diff_deg=ci['estimate'], ci95_low=ci['ci95_low'], ci95_high=ci['ci95_high']))
    gate = rec['stratum'][cfg['gate_horizon'] - 1]
    if gate['issues'] < st['min_issues'] or gate['ci95_high'] is None:
        status = 'not_estimable'
    else:
        status = 'pass' if gate['ci95_high'] < 0 else 'not_detected'
    rec.update(gate=gate, status=status)
    return rec


def wake_statistic(dexp, e, issue, delta):
    """S = mean over issues of (mean over h of [mean e(entering) - mean e(leaving)]); entering dexp >= +delta, leaving
    dexp <= -delta; an (issue, h) cell missing either group is skipped."""
    uh, inv = np.unique(issue, return_inverse=True)
    if not finite(delta) or delta <= 0:
        return dict(S=None, issues=0, cells=0, one_group=0, values=np.zeros(0), issue_hours=np.zeros(0, np.int64))
    ok_e = np.isfinite(e)
    ent, lea = ok_e & (dexp >= delta), ok_e & (dexp <= -delta)
    sums = {}
    for name, m in (('ent', ent), ('lea', lea)):
        s, c = np.zeros((len(uh), 4)), np.zeros((len(uh), 4))
        np.add.at(s, inv, np.where(m, e, 0.0))
        np.add.at(c, inv, m.astype(float))
        sums[name] = (s, c)
    (se, ce), (sl, cl) = sums['ent'], sums['lea']
    ok = (ce > 0) & (cl > 0)
    cell = np.where(ok, se / np.maximum(ce, 1) - sl / np.maximum(cl, 1), np.nan)
    has = ok.any(1)
    values = np.nanmean(cell[has], axis=1) if has.any() else np.zeros(0)
    return dict(S=float(values.mean()) if len(values) else None, issues=int(has.sum()), cells=int(ok.sum()),
                one_group=int(((ce > 0) ^ (cl > 0)).sum()), values=values, issue_hours=uh[has])


def exposure_change(rows, layer, bearing, weight, half_width):
    now = exposure(rows['ti'], rows['t'][:, None], bearing, weight, half_width)
    return exposure(rows['ti'], rows[layer], bearing, weight, half_width) - now


def b_wake(rows, layer, geos, cfg, st):
    """One layer ('obs' diagnostic or 'gfs' pre-known): delta per geometry from V1, S on V2; pass when the true
    layout's ci95_high < 0 and S is below every required, estimable control S."""
    out, arrays = dict(geometries={}), None
    for name, bearing, weight in geos:
        dex = {s: exposure_change(r, layer, bearing, weight, cfg['sector_half_width_deg']) for s, r in rows.items()}
        v1 = np.abs(dex['V1'][np.isfinite(dex['V1'])])
        nz = v1[v1 > 0]
        delta = float(np.median(nz)) if len(nz) else None
        s = wake_statistic(dex['V2'], rows['V2']['e'], rows['V2']['issue'], delta)
        rec = dict(delta=delta, v1_nonzero_cells=int(len(nz)), pairs=int((weight > 0).sum()),
                   **{k: s[k] for k in ('S', 'issues', 'cells', 'one_group')})
        if name == 'true':
            rec['ci'] = block_ci(s['values'], {**st}) if s['issues'] else dict(estimate=None, ci95_low=None,
                                                                                ci95_high=None, clusters=0)
            arrays = dict(dexp_V1=dex['V1'], dexp_V2=dex['V2'], issue_values=s['values'], issue_hours=s['issue_hours'])
        out['geometries'][name] = rec
    t = out['geometries']['true']
    controls = [r['S'] for n, r in out['geometries'].items()
                if n != 'true' and finite(r['S']) and r['issues'] >= st['min_issues']]
    if len(controls) != len(geos) - 1 or t['issues'] < st['min_issues'] or t['ci']['ci95_high'] is None:
        status = 'not_estimable'
    elif t['ci']['ci95_high'] < 0 and all(t['S'] < c for c in controls):
        status = 'pass'
    else:
        status = 'not_detected'
    out.update(status=status, finite_controls=len(controls), control_min=min(controls) if controls else None)
    return out, arrays


def b_farm(farm, packs, lug, uv, static, scaler, cfg, st, n_perm, store):
    delay = cfg['nominal_delay_hours']
    n_t = len(static['ids'])

    def tindex(t):
        return static_index(static['ids'], t)
    binding = {s: bind_block(p['x50'][:, -1, 20:49], hours_of(p['issue']), uv, scaler['nwp_mean'],
                             scaler['nwp_scale'], delay, cfg['binding_tolerance']) for s, p in packs.items()}
    table = direction_table(packs, tindex, n_t, scaler, cfg)
    hours = table['h0'] + np.arange(table['theta'].shape[0])
    g0 = gfs_direction(uv, hours, delay, [0])[:, 0]
    offsets, n_off = np.full(n_t, np.nan), np.zeros(n_t, int)
    for j in range(n_t):
        sel = table['train'][:, j] & np.isfinite(table['theta'][:, j]) & np.isfinite(g0)
        n_off[j] = int(sel.sum())
        if sel.any():
            offsets[j] = float(circ_mean(table['theta'][sel, j] - g0[sel]))
    obs = Hourly(table['h0'], farm_direction(table['theta'] - offsets[None, :], cfg['min_turbine_fraction'], n_t))
    # B-dir on the V2 issues
    uh = np.unique(hours_of(packs['V2']['issue']))
    th_t, th_h = obs.at(uh), obs.at(uh[:, None] + HORIZONS[None, :])
    g_h = gfs_direction(uv, uh, delay, HORIZONS)
    bdir = b_dir(th_t, th_h, g_h, cfg, st)
    # B-wake on V1 (delta, residual bias) and V2 (S)
    rows = {}
    for s in ('V1', 'V2'):
        p = packs[s]
        ih = hours_of(p['issue'])
        rows[s] = dict(ti=tindex(p['turbines']), issue=ih, e=p['truth'].astype(float) - lug[s], t=obs.at(ih),
                       obs=obs.at(ih[:, None] + HORIZONS[None, :]), gfs=gfs_direction(uv, ih, delay, HORIZONS))
    bias = np.full(n_t, np.nan)
    for j in np.unique(rows['V1']['ti']):
        bias[j] = rows['V1']['e'][rows['V1']['ti'] == j].mean()
    for r in rows.values():
        r['e'] = r['e'] - bias[r['ti']][:, None]
    geos = geometries(static, cfg, n_perm)
    wake, arrays = {}, {}
    for layer in ('obs', 'gfs'):
        wake[layer], arrays[layer] = b_wake(rows, layer, geos, cfg, st)
    level, stop = chain_level([bdir['status'], wake['obs']['status'], wake['gfs']['status']])
    store.put(f'B/{farm}_dir.npz', issue_hours=uh, theta_t=th_t, theta_th=th_h, gfs_th=g_h)
    store.put(f'B/{farm}_wake.npz', V2_issue=rows['V2']['issue'], V2_turbine_row=rows['V2']['ti'],
              V2_residual=rows['V2']['e'], V2_theta_t=rows['V2']['t'], V2_obs=rows['V2']['obs'],
              V2_gfs=rows['V2']['gfs'], **{f'{lay}_{k}': v for lay, a in arrays.items() for k, v in a.items()})
    return dict(binding=binding, direction=dict(table['audit'], offsets_deg=offsets, offset_hours=n_off,
                                                farm_hours=int(np.isfinite(obs.values).sum()),
                                                v2_issues=int(len(uh))),
                static=dict(n_turbines=n_t, rotor_m=sorted(set(static['rotor'].tolist())), path=static['path']),
                dir=bdir, wake=wake, level=level, stop=stop)


def smoke_subset(protocol, farm, packs, preds, x2):
    k, days = protocol['smoke']['issues'], protocol['smoke']['train_days']
    rows = {s: first_issues(packs[s]['issue'], k) for s in ('V1', 'V2') if s in packs}
    if 'train' in packs:
        rows['train'] = as_ns(packs['train']['issue']) >= ns_stamp(protocol['splits'][farm]['V1'][0]) - days * 24 * NS_PER_HOUR
    packs = {s: x2.subset(p, rows[s]) for s, p in packs.items()}
    return packs, {s: v[rows[s]] for s, v in preds.items()}


def mode_B(args, protocol, out, clock):
    from scripts import run_wjb as wjb, run_x2 as x2
    cfg, st = protocol['I0B'], stats_cfg(protocol, args.smoke)
    uvrun = upstream(args, 'uv')
    if uvrun['status'] != 'completed':
        raise ValueError(f'B needs a completed uv run of this commit and smoke flag ({uvrun["status"]})')
    refs = wjb.References(args, protocol)
    x1p = read(ROOT / 'configs/x1_protocol.json')
    n_perm = protocol['smoke']['permutations'] if args.smoke else cfg['permutations']
    store, res = Store(out), dict(statistics=st, permutations=n_perm, guard=wjb.guard_controls(), farms={})
    for farm, spec in x2.farms(x1p).items():
        packs, full, _ = wjb.load_dev(args, farm, spec, protocol, dict(smoke=False))
        lug = x2_predictions(refs, x2, farm, packs, 'LUG', ('V1', 'V2'))
        if args.smoke:
            packs, lug = smoke_subset(protocol, farm, packs, lug, x2)
        static = static_table(args.data_root, farm, protocol)
        rec = b_farm(farm, packs, lug, load_uv(uvrun, farm), static, load_scaler(args, farm, protocol), cfg, st,
                     n_perm, store)
        rec['full'] = full
        res['farms'][farm] = rec
        del packs
        clock.check(out, f'{farm} level {rec["level"]} (stop {rec["stop"]})')
    res['conclusion'] = b_conclusion({f: (r['level'], r['stop']) for f, r in res['farms'].items()}, cfg['arms'])
    finish(out, store, res, clock)


# ============================================================================ mode C (I0-C, G-2)
def fallback_scales(keys, fit, ae, issue, target, cfg):
    """Interval half-width per target cell: the interval_level empirical quantile (quantile_method) of |e| over the
    calibration cells of its group; groups with fewer than min_cell_issues independent issues fall back to the next
    (coarser) key; the last key is always used.  -> (scale [N] NaN off target, level used [N])."""
    n = len(keys[0])
    scale, used, todo = np.full(n, np.nan), np.full(n, -1), np.asarray(target, bool).copy()
    for li, k in enumerate(keys):
        last = li == len(keys) - 1
        uk, inv = np.unique(k[fit], return_inverse=True)
        qv, ni = np.empty(len(uk)), np.empty(len(uk), int)
        for gi in range(len(uk)):
            sel = inv == gi
            qv[gi] = np.quantile(ae[fit][sel], cfg['interval_level'], method=cfg['quantile_method'])
            ni[gi] = len(np.unique(issue[fit][sel]))
        idx = np.flatnonzero(todo)
        if not len(uk) or not len(idx):
            continue
        pos = np.clip(np.searchsorted(uk, k[idx]), 0, len(uk) - 1)
        ok = (uk[pos] == k[idx]) & ((ni[pos] >= cfg['min_cell_issues']) | last)
        scale[idx[ok]], used[idx[ok]] = qv[pos[ok]], li
        todo[idx[ok]] = False
    if todo.any():
        raise ValueError(f'{int(todo.sum())} interval cells without any calibration group')
    return scale, used


def winkler(scale, ae, alpha):
    return 2 * scale + (2 / alpha) * np.maximum(ae - scale, 0)


def permute_blocks(values, layer, active, issue, rng, block):
    """Within each layer (active cells only), cut the issue-ordered cells into blocks of `block` consecutive issues,
    shuffle the block order and lay the values back in the original positions."""
    out = values.copy()
    for lk in np.unique(layer[active]):
        idx = np.flatnonzero(active & (layer == lk))
        idx = idx[np.argsort(issue[idx], kind='stable')]
        b = np.unique(issue[idx], return_inverse=True)[1] // block
        source = np.concatenate([idx[b == pb] for pb in rng.permutation(int(b.max()) + 1)])
        out[idx] = values[source]
    return out


def rel_gain(wb, wd, sel, issue, st):
    """sum(Wb - Wd) / sum(Wb) on the selected cells; issue-cluster block bootstrap."""
    u, inv = np.unique(issue[sel], return_inverse=True)
    num = np.bincount(inv, weights=(wb - wd)[sel], minlength=len(u))
    den = np.bincount(inv, weights=wb[sel], minlength=len(u))
    ci = block_ci(num, st, counts=den) if len(u) else dict(estimate=None, ci95_low=None, ci95_high=None, clusters=0)
    return dict(gain=ci['estimate'], ci95_low=ci['ci95_low'], ci95_high=ci['ci95_high'], issues=int(len(u)),
                cells=int(sel.sum()))


def interval_eval(rows, cfg, st, n_perm, rng):
    """D-conditioned vs baseline 90 % intervals around the routed prediction (plan lines 81-91)."""
    alpha = 1 - cfg['interval_level']
    issue, R = rows['issue'], len(rows['issue'])
    uniq = np.unique(issue)
    cut = uniq[int(len(uniq) * cfg['calibration_fraction'])]
    cal_r, eva_r = issue < cut, issue >= cut + cfg['gap_hours'] * NS_PER_HOUR
    pred, m = rows['route'], rows['m'].astype(int)
    ae = np.abs(rows['truth'] - pred).ravel()
    hh = np.broadcast_to(np.arange(4), (R, 4))
    iss = np.broadcast_to(issue[:, None], (R, 4)).ravel()
    cal, eva = (np.broadcast_to(x[:, None], (R, 4)) for x in (cal_r, eva_r))
    probs = np.linspace(0, 1, cfg['power_bins'] + 1)[1:-1]
    edges = np.stack([np.quantile(pred[cal_r, j], probs) for j in range(4)])
    q = np.stack([np.searchsorted(edges[j], pred[:, j], side='right') for j in range(4)], 1)
    keys = [(hh + 10 * m + 100 * q).ravel(), (hh + 10 * m).ravel(), hh.ravel()]
    s_base, lvl_base = fallback_scales(keys, cal.ravel(), ae, iss, eva.ravel(), cfg)

    covered_cal = cal & (m == 1)
    calibrated = covered_cal.any(axis=0)
    covered_eval = eva & (m == 1)
    missing_cal = covered_eval.any(axis=0) & ~calibrated

    def d_model(D):
        thr = np.full(4, np.nan)
        for j in np.flatnonzero(calibrated):
            thr[j] = np.quantile(D[covered_cal[:, j], j], cfg['d_quantile'])
        g = (D > thr[None, :]).astype(int)
        dkeys = [(hh + 100 * q + 1000 * g).ravel(), (hh + 1000 * g).ravel(), hh.ravel()]
        use_d = covered_eval & calibrated
        s1, lvl = fallback_scales(dkeys, covered_cal.ravel(), ae, iss, use_d.ravel(), cfg)
        return np.where(use_d.ravel(), s1, s_base), thr, lvl
    s_d, thr, lvl_d = d_model(rows['D'])
    wb, wd = winkler(s_base, ae, alpha), winkler(s_d, ae, alpha)
    part = np.broadcast_to((rows['partial'] & eva_r)[:, None], (R, 4)).ravel()
    allv = eva.ravel()
    real = rel_gain(wb, wd, part, iss, st)
    worsen = float((wd[allv].sum() - wb[allv].sum()) / wb[allv].sum()) if allv.any() else None
    seg = np.where(cal_r, 0, np.where(eva_r, 1, 2))
    layer = (seg[:, None] * 10 ** 6 + rows['d'][:, None] * 10 ** 3 + hh * 10 + q).ravel()
    perm = []
    for _ in range(n_perm):
        dp = permute_blocks(rows['D'].ravel(), layer, (m == 1).ravel(), iss, rng, cfg['permutation_block_issues'])
        sp = d_model(dp.reshape(R, 4))[0]
        w = winkler(sp, ae, alpha)
        perm.append(float((wb[part] - w[part]).sum() / wb[part].sum()) if part.any() else np.nan)
    cover = rows['m'].sum(1)
    cls = np.broadcast_to(np.where(cover == 4, 'full', np.where(cover == 0, 'outage', 'partial'))[:, None],
                          (R, 4)).ravel()
    states = []
    for c in ('full', 'partial', 'outage'):
        for mv in (1, 0):
            sel = allv & (cls == c) & (m.ravel() == mv)
            if sel.any():
                states.append(dict(window=c, m=mv, cells=int(sel.sum()),
                                   **{f'{n}_{k}': v for n, s, w in (('base', s_base, wb), ('D', s_d, wd))
                                      for k, v in (('coverage', float(np.mean(ae[sel] <= s[sel]))),
                                                   ('width', float(np.mean(2 * s[sel]))),
                                                   ('winkler', float(np.mean(w[sel]))))}))
    pm = float(np.nanmean(perm)) if perm and np.isfinite(perm).any() else None
    g = real['gain']
    if missing_cal.any() or real['issues'] < st['min_issues'] or g is None or real['ci95_low'] is None:
        status = 'not_estimable'
    elif (g >= cfg['interval_gain_min'] and real['ci95_low'] > 0 and worsen is not None
          and worsen <= cfg['full_window_worsen_max'] and pm is not None and pm < cfg['permutation_ratio_max'] * g):
        status = 'pass'
    else:
        status = 'not_detected'
    return dict(cut=str(np.datetime64(int(cut), 'ns')), calibration_rows=int(cal_r.sum()), evaluation_rows=int(eva_r.sum()),
                power_edges_kw=edges, d_threshold_kw=thr, baseline_only_horizons=HORIZONS[missing_cal].tolist(),
                partial=real, full_window_worsening=worsen,
                permutation_gains=perm, permutation_mean=pm, states=states, status=status,
                fallback_levels=dict(base=np.bincount(lvl_base[lvl_base >= 0], minlength=3),
                                     D=np.bincount(lvl_d[lvl_d >= 0], minlength=3)))


def c_farm(farm, sub, x2a, x5p, rows_mask, blocks, cfg, st, n_perm, store, compare):
    delays = cfg['delays']
    truth, issue = sub['truth'].astype(float), as_ns(sub['issue'])
    LU = x2a['LU'][rows_mask]
    stack, freq = {k: [] for k in ('d', 'issue', 'm', 'route', 'truth', 'D', 'LU', 'LUG6', 'MIX', 'SAME', 'FALLBACK',
                                   'partial')}, {}
    for d in delays:
        lug6, lg6, mix, same = (x5p[name, d][rows_mask] for name in ('LUG_d6', 'LG_d6', 'LUG_mix', 'LUG_same'))
        m = blocks[d][:, cfg['validity_columns'][0]:cfg['validity_columns'][1]] > 0.5
        route = np.where(m, lug6, LU)
        cover = m.sum(1)
        if not (np.array_equal(route[cover == 4], lug6[cover == 4]) and np.array_equal(route[cover == 0], LU[cover == 0])):
            raise ValueError(f'{farm} d={d}: routing endpoints differ from LUG_d6@d / LU')
        freq[str(d)] = {str(c): dict(rows=int((cover == c).sum()), issues=int(len(np.unique(issue[cover == c]))))
                        for c in range(5)}
        partial = (cover > 0) & (cover < 4)
        for k, v in (('d', np.full(len(truth), d)), ('issue', issue), ('m', m), ('route', route), ('truth', truth),
                     ('D', np.abs(lg6 - LU)), ('LU', LU), ('LUG6', lug6), ('MIX', mix), ('SAME', same),
                     ('FALLBACK', np.where((cover < 4)[:, None], LU, lug6)), ('partial', partial)):
            stack[k].append(v)
    rows = {k: np.concatenate(v) for k, v in stack.items()}
    P = rows['partial']
    outside = sorted({int(d) for d in rows['d'][P]} - set(cfg['partial_delays']))
    n_iss = int(len(np.unique(rows['issue'][P])))
    routing = dict(partial_rows=int(P.sum()), partial_issues=n_iss, partial_outside_planned_delays=outside,
                   comparisons={}, report_only={})
    if P.sum():
        args_ = (rows['truth'][P], rows['issue'][P])
        for name, key in (('LUG_d6@d', 'LUG6'), ('LUG_mix@d', 'MIX'), ('LU', 'LU'), ('whole_window_fallback', 'FALLBACK')):
            routing['comparisons'][name] = compare(st, rows['route'][P], rows[key][P], *args_)
        routing['report_only']['LUG_d (same-delay expert)'] = compare(st, rows['route'][P], rows['SAME'][P], *args_)
    comps = routing['comparisons'].values()
    if n_iss < st['min_issues'] or not comps:
        routing['status'] = 'not_estimable'
    else:
        routing['status'] = 'pass' if all(c['ci95_low'] > 0 for c in comps) else 'not_detected'
    rng = np.random.default_rng(cfg['permutation_seed'])
    intervals = interval_eval(rows, cfg, st, n_perm, rng)
    store.put(f'C/{farm}_rows.npz', **rows)
    return dict(frequencies=freq, routing=routing, intervals=intervals)


def mode_C(args, protocol, out, clock):
    from scripts import run_wjb as wjb, run_x2 as x2
    cfg, st = protocol['I0C'], stats_cfg(protocol, args.smoke)
    refs = wjb.References(args, protocol)
    paths = protocol['references']['x5']['paths']
    x1p = read(ROOT / 'configs/x1_protocol.json')
    n_perm = protocol['smoke']['permutations'] if args.smoke else cfg['permutations']
    store, res = Store(out), dict(statistics=st, permutations=n_perm, guard=wjb.guard_controls(), farms={})
    for farm, spec in x2.farms(x1p).items():
        packs, full, _ = wjb.load_dev(args, farm, spec, protocol, dict(smoke=False))
        v2 = packs['V2']
        del packs
        n = len(v2['truth'])
        x2a = {a: x2_predictions(refs, x2, farm, {'V2': v2}, a, ('V2',))['V2'] for a in ('LU', 'LG', 'LUG')}
        x5p = {}
        for name in ('LUG_d6', 'LG_d6', 'LUG_mix', 'LUG_same'):
            for d in cfg['delays']:
                a = np.asarray(refs.x5(paths[name].format(farm=farm, d=d), n), np.float64)
                if a.shape != (n, 4) or not np.isfinite(a).all():
                    raise ValueError(f'{farm}: X5 {name}@{d} misaligned with V2')
                x5p[name, d] = a
        lu6 = np.asarray(refs.x5(paths['LU_d6'].format(farm=farm), n), np.float64)
        ident = {'X5 LUG_d6@6 == X2 LUG': np.array_equal(x5p['LUG_d6', 6], x2a['LUG']),
                 'X5 LG_d6@6 == X2 LG': np.array_equal(x5p['LG_d6', 6], x2a['LG']),
                 'X5 D6 LU == X2 LU': np.array_equal(lu6, x2a['LU'])}
        if not all(ident.values()):
            raise ValueError(f'{farm}: X5 / X2 identity checks failed {ident}')
        rows_mask = first_issues(v2['issue'], protocol['smoke']['issues']) if args.smoke else np.ones(n, bool)
        sub = x2.subset(v2, rows_mask)
        blocks = wjb.gfs_blocks(args, farm, {'V2': sub}, {'V2': cfg['delays']}, protocol, out)['V2']
        rec = c_farm(farm, sub, x2a, x5p, rows_mask, blocks, cfg, st, n_perm, store, wjb.compare)
        rec.update(identity=ident, full=full, windows=int(rows_mask.sum()))
        res['farms'][farm] = rec
        clock.check(out, f'{farm} routing {rec["routing"]["status"]}, intervals {rec["intervals"]["status"]}')
    for part in ('routing', 'intervals'):
        n_pass = sum(r[part]['status'] == 'pass' for r in res['farms'].values())
        res[part] = dict(passing_farms=n_pass, promoted=n_pass >= cfg['min_farms'])
    finish(out, store, res, clock)


# ============================================================================ mode A (I0-A, #10)
def parse_utc(series):
    """Strings -> int64 ns (UTC) and a present mask; non-empty strings that do not parse raise."""
    import pandas as pd
    s = series.astype('string').str.strip()
    s = s.mask(s == '')
    try:
        t = pd.to_datetime(s, utc=True, format='ISO8601')
    except (ValueError, TypeError):
        t = pd.to_datetime(s, utc=True, format='mixed')
    a = t.dt.tz_convert(None).to_numpy(dtype='datetime64[ns]')
    present = ~np.isnat(a)
    return np.where(present, a.astype(np.int64), 0), present


def read_status_csv(raw, cols):
    """Greenbyte status export: '#' metadata lines, then the header (possibly '#'-prefixed)."""
    import pandas as pd
    lines = raw.decode('utf-8-sig', errors='replace').splitlines()
    head = next((i for i, line in enumerate(lines) if line.lstrip('#').strip().startswith(cols['start'])), None)
    if head is None:
        raise ValueError('Status header not found')
    names = [n.strip() for n in next(csv.reader([lines[head].lstrip('#').strip()]))]
    df = pd.read_csv(io.StringIO('\n'.join(lines[head + 1:])), names=names, header=None, dtype=str,
                     keep_default_na=False, na_values=[''])
    if cols['end'] in df:
        end = df[cols['end']].astype('string')
        df[cols['end']] = end.mask(end.str.strip().eq('-'))
    return df


def read_alarmlog_csv(raw):
    import pandas as pd
    df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, na_values=[''], encoding='utf-8-sig')
    df.columns = [str(c).strip() for c in df.columns]
    return df


def alarm_records(data_root, farm, cfg, static, dev_end_ns, smoke_year):
    """Development-year alarm / status records of one farm: pack turbine id, start, end (clipped to dev_end), code."""
    a = cfg['archives'][farm]
    cols, member_re = cfg['columns'][a['format']], re.compile(a['member'])
    forbidden = re.compile(cfg['forbidden_column_pattern'])
    station_to_id = dict(zip(static['station'].tolist(), static['ids'].tolist())) if static['station'] is not None else {}
    number_to_id = dict(zip(static['number'].tolist(), static['ids'].tolist()))
    tid, start, end, has_end, code = [], [], [], [], []
    info = dict(files=0, members=0, rows=0, columns=set(), unknown_turbine_rows=0, no_start_dropped=0)
    for name, sha in sorted(a['files'].items()):
        if smoke_year is not None and int(re.search(r'(20\d\d)', name).group(1)) != smoke_year:
            continue
        info['files'] += 1
        with zipfile.ZipFile(checked(Path(data_root) / a['dir'] / name, sha)) as z:
            for member in sorted(z.namelist()):
                mm = member_re.search(member)
                if not mm:
                    continue
                raw = z.read(member)
                df = read_status_csv(raw, cols) if a['format'] == 'status' else read_alarmlog_csv(raw)
                missing = [cols[k] for k in ('start', 'end', 'code') if cols[k] not in df.columns]
                if missing:
                    raise ValueError(f'{farm} {member}: columns {missing} missing')
                info['columns'] |= set(df.columns)
                info['members'] += 1
                info['rows'] += len(df)
                if a['format'] == 'status':
                    ids = np.full(len(df), number_to_id.get(int(mm.group(2)), -1), np.int64)
                else:
                    import pandas as pd
                    st_nr = pd.to_numeric(df[cols['station']], errors='coerce').fillna(-1).astype(np.int64).to_numpy()
                    ids = np.array([station_to_id.get(int(s), -1) for s in st_nr], np.int64)
                s, s_ok = parse_utc(df[cols['start']])
                e, e_ok = parse_utc(df[cols['end']])
                keep = (ids >= 0) & s_ok
                info['unknown_turbine_rows'] += int((ids < 0).sum())
                info['no_start_dropped'] += int(((ids >= 0) & ~s_ok).sum())
                tid.append(ids[keep]), start.append(s[keep]), end.append(e[keep]), has_end.append(e_ok[keep])
                code.append(df[cols['code']].fillna('').astype(str).str.strip().to_numpy()[keep])
    bad = sorted(c for c in info['columns'] if forbidden.search(c))
    if bad:
        raise ValueError(f'{farm}: receive / create / modify columns {bad} contradict receipt item 5')
    cat = (lambda xs, dtype: np.concatenate(xs) if xs else np.zeros(0, dtype))
    tid, start, end, has_end, code = (cat(tid, np.int64), cat(start, np.int64), cat(end, np.int64),
                                      cat(has_end, bool), cat(code, object))
    dev = start < dev_end_ns
    info.update(after_dev_end_dropped=int((~dev).sum()))
    tid, start, end, has_end, code = tid[dev], start[dev], end[dev], has_end[dev], code[dev]
    clip = has_end & (end >= dev_end_ns)
    end = np.where(clip, dev_end_ns, end)
    invalid = has_end & (end < start)
    info.update(clipped_to_dev_end=int(clip.sum()), end_before_start_dropped=int(invalid.sum()),
                records=int((~invalid).sum()), with_end=int((has_end & ~invalid).sum()),
                without_end=int((~has_end).sum()), columns=sorted(info['columns']))
    keep = ~invalid
    return dict(tid=tid[keep], start=start[keep], end=end[keep], has_end=has_end[keep], code=code[keep]), info


def stab(win_issue, win_tid, rec_tid, rec_start, rec_end, lag_ns):
    """Active count per window: records with start + L <= t < end + L of the window's turbine."""
    count = np.zeros(len(win_issue), np.int64)
    for t in np.unique(win_tid):
        wi = np.flatnonzero(win_tid == t)
        order = np.argsort(win_issue[wi], kind='stable')
        ws = win_issue[wi][order]
        r = rec_tid == t
        lo = np.searchsorted(ws, rec_start[r] + lag_ns, side='left')
        hi = np.searchsorted(ws, rec_end[r] + lag_ns, side='left')
        ok = hi > lo
        diff = np.zeros(len(ws) + 1, np.int64)
        np.add.at(diff, lo[ok], 1)
        np.add.at(diff, hi[ok], -1)
        count[wi[order]] = np.cumsum(diff)[:-1]
    return count


def episodes(rec_tid, rec_start, rec_end, lag_ns):
    """Merged activity intervals per turbine ([start + L, end + L) overlapping or touching): (tid, lo, hi)."""
    out = []
    for t in np.unique(rec_tid):
        r = rec_tid == t
        lo, hi = rec_start[r] + lag_ns, rec_end[r] + lag_ns
        o = np.argsort(lo, kind='stable')
        lo, hi = lo[o], hi[o]
        run_hi = np.maximum.accumulate(hi)
        new = np.r_[True, lo[1:] > run_hi[:-1]]
        out.append((np.full(int(new.sum()), t), lo[new], np.maximum.reduceat(hi, np.flatnonzero(new))))
    if not out:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64)
    return tuple(np.concatenate(x) for x in zip(*out))


def ue_rule(win, err, recs, unseen, lag_ns, rule, dev_end_ns, threshold):
    """U_E and its companions for one replay rule ('plan_literal' or 'closed_only')."""
    if rule == 'plan_literal':
        end = np.where(recs['has_end'], recs['end'], dev_end_ns)
        sel = np.ones(len(end), bool)
    else:
        end, sel = recs['end'], recs['has_end']
    tid, start, end, unseen = recs['tid'][sel], recs['start'][sel], end[sel], unseen[sel]
    active = stab(win['issue'], win['tid'], tid, start, end, lag_ns) > 0
    act_unseen = stab(win['issue'], win['tid'], tid[unseen], start[unseen], end[unseen], lag_ns) > 0
    w_err = err.sum(1)
    den = float(w_err.sum())
    num = float(w_err[active].sum())
    ep_t, ep_lo, ep_hi = episodes(tid, start, end, lag_ns)
    ep_id = np.full(len(w_err), -1)
    for t in np.unique(win['tid'][active]):
        k = np.flatnonzero(ep_t == t)
        wi = np.flatnonzero(active & (win['tid'] == t))
        j = np.searchsorted(ep_lo[k], win['issue'][wi], side='right') - 1
        inside = (j >= 0) & (win['issue'][wi] < ep_hi[k][np.maximum(j, 0)])
        if not inside.all():
            raise ValueError('Active window outside every merged episode')
        ep_id[wi] = k[j]
    per_ep = np.bincount(ep_id[active], weights=w_err[active], minlength=len(ep_t)) if active.any() else np.zeros(0)
    largest = float(per_ep.max()) if len(per_ep) else 0.0
    ue = num / den if den > 0 else None
    return dict(rule=rule, records=int(sel.sum()), U_E=ue, event_windows=int(active.sum()),
                event_window_share=float(active.mean()) if len(active) else None,
                independent_events=int((per_ep > 0).sum()) if len(per_ep) else 0,
                unseen_code_window_share=float(act_unseen[active].mean()) if active.any() else None,
                U_E_without_largest_event=(num - largest) / den if den > 0 else None,
                required_event_window_reduction=(threshold / ue) if ue else None,
                meets_threshold=bool(ue is not None and ue >= threshold)), active, ep_id


def mode_A(args, protocol, out, clock):
    from scripts import run_wjb as wjb, run_x2 as x2
    cfg = protocol['I0A']
    refs = wjb.References(args, protocol)
    x1p = read(ROOT / 'configs/x1_protocol.json')
    lag = int(cfg['replay_lag_hours']) * NS_PER_HOUR
    store, res = Store(out), dict(guard=wjb.guard_controls(), farms={})
    for farm, spec in x2.farms(x1p).items():
        if cfg['mode'][farm] == 'not_estimable':
            reason = cfg['excluded_replay_sources'][farm]
            res['farms'][farm] = dict(mode='not_estimable', realtime='not_estimable', reason=reason, rules={})
            clock.check(out, f'{farm} replay skipped: {reason}')
            continue
        if cfg['mode'][farm] != 'replay':
            raise NotImplementedError('Real-time reconstruction needs receive times per message (receipt item 5)')
        packs, full, units = wjb.load_dev(args, farm, spec, protocol, dict(smoke=False))
        packs = {s: packs[s] for s in ('V1', 'V2')}
        lug = x2_predictions(refs, x2, farm, packs, 'LUG', ('V1', 'V2'))
        if args.smoke:
            keep = first_issues(packs['V2']['issue'], protocol['smoke']['issues'])
            packs, lug = {'V2': x2.subset(packs['V2'], keep)}, {'V2': lug['V2'][keep]}
        win = dict(issue=np.concatenate([as_ns(p['issue']) for p in packs.values()]),
                   tid=np.concatenate([np.asarray(p['turbines'], np.int64) for p in packs.values()]))
        err = np.concatenate([np.abs(packs[s]['truth'].astype(float) - lug[s]) for s in packs])
        static = static_table(args.data_root, farm, protocol)
        dev_end = ns_stamp(protocol['dev_end'][farm])
        smoke_year = int(protocol['splits'][farm]['V2'][0][:4]) if args.smoke else None
        recs, info = alarm_records(args.data_root, farm, cfg, static, dev_end, smoke_year)
        v1_start = ns_stamp(protocol['splits'][farm]['V1'][0])
        seen = set(recs['code'][recs['start'] < v1_start].tolist())
        unseen = np.array([c not in seen for c in recs['code']], bool)
        rec = dict(mode='replay', realtime='not_estimable', mode_basis=cfg['mode_basis'], archive=info,
                   windows=int(len(win['issue'])), codes_seen_before_V1=len(seen), full=full, rules={})
        arrays = dict(issue=win['issue'], turbine=win['tid'], abs_error=err)
        for rule in cfg['replay_rules']:
            rec['rules'][rule], active, ep = ue_rule(win, err, recs, unseen, lag, rule, dev_end, cfg['ue_threshold'])
            arrays[f'{rule}_active'], arrays[f'{rule}_episode'] = active, ep
        store.put(f'A/{farm}_windows.npz', **arrays)
        res['farms'][farm] = rec
        clock.check(out, f'{farm} U_E ' + ', '.join(f'{k} {v["U_E"]}' for k, v in rec['rules'].items()))
    hot_ne = res['farms']['HoT']['realtime'] == 'not_estimable'
    res['gate'] = dict(basis=cfg['gate_basis'], hot_realtime_not_estimable=hot_ne,
                       realtime_gate_closed=bool(hot_ne or all(res['farms'][f]['realtime'] == 'not_estimable'
                                                               for f in ('Kelmarsh', 'Penmanshiel'))),
                       reason='missing visibility (no receive times, terminal single records), not a physical refutation')
    finish(out, store, res, clock)


# ============================================================================ report
def fmt(x, nd=3):
    return '—' if x is None else (f'{x:.{nd}f}' if isinstance(x, float) else str(x))


def summary_md(res):
    lines = ['# I0 摘要（探索性，开发段 V2 多次复用，单种子；不作方法主张）', '',
             f'- 提交 {res["commit"]}；冒烟 {res["smoke"]}；统计 {res["statistics"]}', '']
    lines.append('## 模式状态')
    lines += [f'- {m}: {s}' for m, s in res['modes'].items()] + ['']
    b = res.get('B')
    if b:
        lines += ['## I0-B（G-1）', f'- 结论：{b["conclusion"]["text"]}；臂：{b["conclusion"]["arms"]}', '',
                  '| 场 | B-dir h=4 层 (起报, 差值°, CI) | 实测层 S (起报, CI) | GFS 层 S | 链级 / 停止 |', '|---|---|---|---|---|']
        for f, r in b['farms'].items():
            g, wo, wg = r['dir']['gate'], r['wake']['obs'], r['wake']['gfs']

            def w(x):
                t = x['geometries']['true']
                return f'{x["status"]} ({t["issues"]}, {fmt(t["S"])}, [{fmt(t["ci"]["ci95_low"])}, {fmt(t["ci"]["ci95_high"])}])'
            lines.append(f'| {f} | {r["dir"]["status"]} ({g["issues"]}, {fmt(g["diff_deg"])}, [{fmt(g["ci95_low"])}, '
                         f'{fmt(g["ci95_high"])}]) | {w(wo)} | {w(wg)} | {r["level"]} / {r["stop"]} |')
        lines.append('')
    c = res.get('C')
    if c:
        lines += ['## I0-C（G-2）', f'- 点路由晋级：{c["routing"]["promoted"]}（{c["routing"]["passing_farms"]} 场）；'
                  f'区间晋级：{c["intervals"]["promoted"]}（{c["intervals"]["passing_farms"]} 场）', '',
                  '| 场 | 部分覆盖起报 | 路由 vs LUG_d6@d / mix / LU / 整窗回退 (增益 kW, CI 下界) | 区间增益 (CI 下界) | 全窗变差 | 置换均值 |',
                  '|---|---|---|---|---|---|']
        for f, r in c['farms'].items():
            ro, iv = r['routing'], r['intervals']
            cmp = '; '.join(f'{fmt(x["gain"])} ({fmt(x["ci95_low"])})' for x in ro['comparisons'].values())
            lines.append(f'| {f} | {ro["partial_issues"]} | {ro["status"]}: {cmp} | {iv["status"]}: '
                         f'{fmt(iv["partial"]["gain"], 4)} ({fmt(iv["partial"]["ci95_low"], 4)}) | '
                         f'{fmt(iv["full_window_worsening"], 4)} | {fmt(iv["permutation_mean"], 4)} |')
        lines.append('')
    a = res.get('A')
    if a:
        lines += ['## I0-A（#10）', f'- 实时跨厂全窗门槛关闭：{a["gate"]["realtime_gate_closed"]}（{a["gate"]["reason"]}）', '',
                  '| 场 | 口径 | U_E | 事件窗 | 独立事件 | 未见码占比 | 去最大事件 U_E | 1%/U_E |', '|---|---|---|---|---|---|---|---|']
        for f, r in a['farms'].items():
            if r.get('mode') == 'not_estimable':
                lines.append(f'| {f} | 回放不可估（{r["reason"]}） | — | — | — | — | — | — |')
            for k, u in r['rules'].items():
                lines.append(f'| {f} | {k} | {fmt(u["U_E"], 4)} | {u["event_windows"]} | {u["independent_events"]} | '
                             f'{fmt(u["unseen_code_window_share"])} | {fmt(u["U_E_without_largest_event"], 4)} | '
                             f'{fmt(u["required_event_window_reduction"])} |')
        lines.append('')
    return '\n'.join(lines) + '\n'


def mode_report(args, protocol, out, clock):
    runs = {m: upstream(args, m) for m in ('uv', 'B', 'C', 'A')}
    status = {m: r['status'] for m, r in runs.items()}
    if args.smoke and any(s != 'completed' for s in status.values()):
        raise ValueError(f'Smoke chain incomplete: {status}')
    launch = read(out / 'launch.json')
    res = dict(commit=launch['commit'], smoke=bool(args.smoke), statistics=stats_cfg(protocol, args.smoke),
               modes={m: ('超预算未完成' if s == 'over_budget' else s) for m, s in status.items()},
               note='three independent criteria, no combined score; exploratory development evidence only')
    for m in ('uv', 'B', 'C', 'A'):
        if status[m] == 'completed':
            res[m] = runs[m]['results']
        elif status[m] in ('failed', 'over_budget'):
            res[m + '_failure'] = runs[m].get('message')
    store = Store(out)
    (out / 'SUMMARY.md').write_text(summary_md(res), encoding='utf-8')
    res['smoke_passed'] = bool(args.smoke and all(s == 'completed' for s in status.values()))
    finish(out, store, res, clock)
    done = read(out / 'completed.json')
    done.update(smoke_passed=res['smoke_passed'], summary_sha256=digest(out / 'SUMMARY.md'))
    save(out / 'completed.json', done)


MODES = {'uv': mode_uv, 'B': mode_B, 'C': mode_C, 'A': mode_A, 'report': mode_report}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=list(MODES), required=True)
    p.add_argument('--logs', type=Path, required=True, help='<data root>/outputs/logs')
    p.add_argument('--base', type=Path, required=True, help='<logs>/I0/i0_<commit>')
    p.add_argument('--protocol-sha256', required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--data-root', type=Path, default=None, help='default: <logs>/../..')
    p.add_argument('--workers', type=int, default=8, help='uv: processes reading GFS cycles')
    p.add_argument('--allow-dirty', action='store_true', help='tests only')
    args = p.parse_args(argv)
    if args.data_root is None:
        args.data_root = Path(args.logs).resolve().parents[1]
    out, protocol = start_run(args, args.mode)
    clock = Clock(protocol, args.mode)
    try:
        if args.mode == 'uv':
            mode_uv(args, protocol, out, clock)
        else:
            from scripts import run_wjb as wjb
            with wjb.dev_only():
                MODES[args.mode](args, protocol, out, clock)
    except BaseException as exc:
        fail(out, exc)
        raise


if __name__ == '__main__':
    main()
