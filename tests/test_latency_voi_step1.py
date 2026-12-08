"""latency-voi-v1 Step 1 runner: isolation, maturity, fold-local scaling, delayed GFS layout, routing, marginals,
shares/gate, shards and protocol lock.  Synthetic data only; the real G1 hourly/nwp_input builders and the real HoT
construction-window rules are imported as references.  No LightGBM / torch needed (fake backbones)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import latency_voi_step1_lib as L  # noqa: E402
from scripts import run_latency_voi_step1 as R  # noqa: E402
from scripts import prepare_g1_batches as g1  # noqa: E402  (reference hourly GFS table and nwp_input)
from scripts import prepare_hot_dev as hot  # noqa: E402  (reference construction windows)

H = L.HOUR
P = L.lock_protocol(R.PROTOCOL, R.PROTOCOL_SHA256, R.PROTOCOL_SHA256)


# ----------------------------------------------------------------------------- protocol lock / paths
def test_protocol_lock(tmp_path):
    assert P['stage'] == 'latency-voi-v1-step1' and P['statistics']['boot']['replicates'] == 2000
    with pytest.raises(ValueError, match='CLI'):
        L.lock_protocol(R.PROTOCOL, '0' * 64, R.PROTOCOL_SHA256)
    data = R.PROTOCOL.read_bytes().replace(b'\r\n', b'\n')
    crlf = tmp_path / 'crlf.json'
    crlf.write_bytes(data.replace(b'\n', b'\r\n'))
    assert L.lock_protocol(crlf, R.PROTOCOL_SHA256, R.PROTOCOL_SHA256) == P          # checkout line endings
    edited = tmp_path / 'edited.json'
    edited.write_bytes(data.replace(b'"replicates": 2000', b'"replicates": 1000'))
    with pytest.raises(ValueError, match='Git blob'):
        L.lock_protocol(edited, R.PROTOCOL_SHA256, R.PROTOCOL_SHA256)
    # the lock runs before the logs root is even resolved
    with pytest.raises(ValueError, match='CLI'):
        R.main(['--logs', str(tmp_path / 'absent'), '--protocol-sha256', '1' * 64, '--mode', 'smoke'])
    with pytest.raises(FileNotFoundError):
        R.main(['--logs', str(tmp_path / 'absent'), '--protocol-sha256', R.PROTOCOL_SHA256, '--mode', 'smoke'])


def test_exact_path_blocks_test_and_sealed_years(tmp_path):
    ok = 'G1/g1c_27312d7_r2/prepared/Kelmarsh/train.npz'
    assert L.exact_path(tmp_path, ok, R.ALLOWED) == tmp_path.resolve() / ok
    with pytest.raises(ValueError, match='allow list'):
        L.exact_path(tmp_path, 'G1/g1c_27312d7_r2/prepared/Kelmarsh/test.npz', R.ALLOWED)
    for bad in ('G1/g1c_27312d7_r2/prepared/Kelmarsh/test.npz', 'X5/Kelmarsh_2022.npy', 'A/hot_2024/V2.npy',
                'A/HoT_2025.npz', 'B/Penmanshiel_2021/x.npy', 'sealed/a.npz', 'a/holdout.npz', 'a/tests/b.npz',
                '../G1/x.npz', 'a/../../b.npz', 'G1\\g1c\\train.npz', str(tmp_path / 'abs.npz')):
        with pytest.raises(ValueError):
            L.exact_path(tmp_path, bad)
    names = R.ALLOWED | R.LOCAL_REFS
    assert len(R.ALLOWED) == 2 * 5 + 8
    assert not any(L.forbidden_part(part) for n in names for part in Path(n).parts)
    import ast
    for script in ('scripts/run_latency_voi_step1.py', 'scripts/latency_voi_step1_lib.py'):
        tree = ast.parse((ROOT / script).read_text(encoding='utf-8'))
        modules = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        modules |= {f'{n.module}.{a.name}' for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        used |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not any(x in m for m in modules for x in ('run_x1', 'run_x2', 'run_x5', 'glob'))
        assert not used & {'load_farm', 'farm_caches', 'glob', 'rglob', 'listdir', 'walk', 'scandir'}
    target = tmp_path / 'real'
    target.mkdir()
    try:
        (tmp_path / 'link').symlink_to(target, target_is_directory=True)
    except OSError:
        return                                           # no symlink privilege on this host
    with pytest.raises(ValueError, match='Redirected'):
        L.exact_path(tmp_path, 'link/a.npz')


# ----------------------------------------------------------------------------- folds / maturity / mix
def windows(n_issues, units=2, start='2019-01-01T00', step=1):
    t0 = np.datetime64(start, 'ns').astype(np.int64)
    issue = np.repeat(t0 + np.arange(n_issues) * step * H, units)
    return issue, issue[:, None] + np.arange(1, 5) * H, np.tile(np.arange(units), n_issues)


def test_train_tail_and_expanding_folds_purge_crossing_windows():
    issue, times, _ = windows(1000)
    uniq = np.unique(issue)
    sp = L.train_split(issue, times, int(L.availability(times).max()))
    assert sp['tail_start'] == uniq[900]
    assert np.all(issue[sp['tail']] >= sp['tail_start']) and sp['tail'].sum() == 200
    assert np.all(L.availability(times[sp['fit']])[:, -1] <= sp['tail_start'])
    assert sp['purged'] == 2 * 4                         # issues start-4h..start-1h: labels mature after start
    first_v1 = int(times.max())
    adjacent = L.train_split(issue, times, first_v1)
    assert L.availability(times[adjacent['tail']]).max() <= first_v1
    assert adjacent['tail'].sum() == sp['tail'].sum() - 2
    block, folds = L.oof_folds(issue, times)
    assert [f['start'] for f in folds] == [uniq[400], uniq[600], uniq[800]]
    assert np.bincount(block).tolist() == [800, 400, 400, 400]
    for b in range(4):                                   # all turbines of one issue share the block
        assert len(np.unique(block[np.isin(issue, issue[block == b])])) == 1
    for f in folds:
        used = f['fit'] | f['tail']
        assert np.all(issue[used] < f['start'])
        assert np.all(L.availability(times[used])[:, -1] <= f['start'])      # target_end + 1h maturity
        assert f['purged_boundary'] == 8 and not np.any(used & f['holdout'])
        assert np.all(issue[f['fit']] < f['tail_start']) and np.all(issue[f['tail']] >= f['tail_start'])
        assert np.all(L.availability(times[f['fit']])[:, -1] <= f['tail_start'])
        if f['end'] is not None:
            assert times[f['holdout'], -1].max() == f['end']
    # a 3-hourly issue grid: only start-3h crosses (labels mature start+2h); start-6h matures at start-1h
    issue3, times3, _ = windows(300, step=3)
    _, folds3 = L.oof_folds(issue3, times3)
    assert all(f['purged_boundary'] == 1 * 2 for f in folds3)


def test_mix_table_is_deterministic_per_issue():
    issue, _, _ = windows(500, units=3)
    a, da = L.mix_table(issue, L.DELAYS)
    b, db = L.mix_table(issue[::-1], L.DELAYS)
    assert np.array_equal(a, b) and np.array_equal(da, db) and len(a) == 500
    ref = np.asarray(L.DELAYS)[np.random.Generator(np.random.PCG64(2024)).integers(0, 5, 500)]
    assert np.array_equal(da, ref) and set(np.unique(da)) == set(L.DELAYS)
    got = L.lookup_delay(issue, a, da)
    assert all(len(np.unique(got[issue == t])) == 1 for t in a[:20])
    with pytest.raises(ValueError):
        L.lookup_delay(np.array([a[-1] + H]), a, da)


# ----------------------------------------------------------------------------- fold-local scaling
def physical_rows(n, rng):
    """HoT-like physical rows: whole-vector gaps plus per-column gaps; row bit = any station gap."""
    rows = rng.normal(3, 2, size=(n, 21))
    st = rows[:, L.STATION]
    st[rng.random(n) < 0.1] = np.nan
    st[rng.random((n, 11)) < 0.05] = np.nan
    rows[:, L.STATION] = st
    rows[:, L.FLAG] = ~np.isfinite(st).all(1)
    return rows.astype(np.float32)


def test_fold_scaler_uses_prefix_rows_only():
    rng = np.random.default_rng(0)
    rows = physical_rows(2000, rng)
    fit_rows = np.arange(1200)
    sc = L.fit_scaler(rows, fit_rows)
    later = rows.copy()
    later[1200:] = later[1200:] * 100 + 50                # tail / holdout / V1 / V2 rows changed
    later[1500:, L.STATION] = np.nan
    sc2 = L.fit_scaler(later, fit_rows)
    for k in ('fill', 'mean', 'scale'):
        assert np.array_equal(sc[k], sc2[k])
    assert np.allclose(sc['fill'], np.nanmean(rows[:1200, L.STATION].astype(float), 0))
    std = L.apply_scaler(rows, sc)
    # a per-column gap is filled, the finite neighbours of the same row keep their own values (G2b common_packs)
    r = next(i for i in range(1200) if 0 < np.isnan(rows[i, L.STATION]).sum() < 11)
    st = rows[r, L.STATION].astype(float)
    finite = np.isfinite(st)
    expect = (np.where(finite, st, sc['fill']) - sc['mean'][L.STATION]) / sc['scale'][L.STATION]
    assert np.allclose(std[r, L.STATION], expect, atol=1e-5)
    # G1: only a row-level bit -> decode_rows makes the whole station vector missing before the prefix fill
    mean, scale = np.full(21, 1.0), np.full(21, 2.0)
    x = rng.normal(size=(4, 21))
    x[:, L.FLAG] = (np.array([0, 1, 0, 1]) - 1.0) / 2.0
    dec = L.decode_rows(x, mean, scale)
    assert dec[:, L.FLAG].tolist() == [0, 1, 0, 1]
    assert np.isnan(dec[[1, 3]][:, L.STATION]).all() and np.isfinite(dec[[0, 2]]).all()


# ----------------------------------------------------------------------------- synthetic GFS / farms
class Forecasts:
    """prepare_g1_batches.PointForecasts.get: NaN block for an absent cycle."""

    def __init__(self, table, sites):
        self.table, self.sites = table, sites

    def get(self, cycle):
        return self.table.get(L.cycle_key(np.datetime64(cycle, 'h').astype(np.int64)),
                              np.full((6, self.sites), np.nan))


def gfs_points(hours, rng, sites=3):
    first = int(L.hours_int(hours[0])) // 6 * 6 - 24
    out = {}
    for c in range(first, int(L.hours_int(hours[-1])) + 1, 6):
        u = rng.random()
        if u < 0.05:
            continue                                     # natural missing cycle
        v = 6 + 2 * np.sin(c / 37) + rng.normal(0, 0.5, size=(6, sites)) + np.arange(6)[:, None] * 0.1
        if u < 0.10:
            v[rng.integers(6), 1] = np.nan               # cycle flag down, site 0 intact
        elif u < 0.13:
            v[rng.integers(6), 0] = np.nan               # natural lead gap at the farm centre
        out[L.cycle_key(c)] = v
    return out


def build_farm(name, tmp, seed, days=(100, 40, 40), units=3, hot_style=False):
    rng = np.random.default_rng(seed)
    start = np.datetime64('2019-01-01T00', 'h')
    Hn = sum(days) * 24
    hours = start + np.arange(Hn)
    U = units
    st = rng.normal(5, 2, size=(Hn, 11))
    st[rng.random(Hn) < 0.04] = np.nan
    st[rng.random((Hn, 11)) < 0.02] = np.nan
    flag = ~np.isfinite(st).all(1)
    if not hot_style:                                   # G1: only the row-level bit survives the frozen pack
        st[flag] = np.nan
    wave = 900 + 600 * np.sin(np.arange(Hn) / 17.0)
    power = np.clip(wave[None] + rng.normal(0, 150, size=(U, Hn)), 0, 2050)
    rows = np.column_stack([rng.normal(size=(U * Hn, 8)), np.tile(st, (U, 1)), np.tile(flag, U),
                            power.ravel()]).astype(np.float32)
    points = gfs_points(hours, rng)
    keys = sorted(points)
    p0 = {k: points[k] + 1.0 for k in keys[::2]}         # overlapping, superseded by points_1
    p0['2022010100'] = np.full((6, 3), 99.0)           # a test-year member that must never be read
    paths = []
    for k, part in enumerate((p0, points)):
        path = tmp / f'{name}_points_{k}.npz'
        np.savez(path, **part)
        paths.append(path)
    # reference frozen pack: the real d6 hourly table and nwp_input of prepare_g1_batches
    obs = rng.normal(6, 2, size=(Hn, 2))
    fit_bounds = [str(start), str(start + days[0] * 24)]
    hourly = g1.prepare_hourly(hours, Forecasts(points, 3), obs, wave / 200, obs * 0, fit_bounds)
    i = np.arange(23, Hn - 4)
    idx = (np.arange(U)[:, None, None] * Hn + i[None, :, None] - 23 + np.arange(24)).reshape(-1, 24)
    hidx = idx % Hn
    turb = np.repeat(np.arange(U), len(i))
    issue = np.datetime64(0, 'ns').astype(np.int64) + hours[hidx[:, -1]].astype('datetime64[ns]').astype(np.int64)
    times = issue[:, None] + np.arange(1, 5) * H
    truth = rows[idx[:, -1:] + np.arange(1, 5), L.POWER].astype(np.float32)
    keep = (hidx >= 3).all(1)
    e = [str(start + d * 24) for d in np.cumsum((0,) + days)]
    tr = L.period(times, e[0:2]).all(1) & keep
    m1, m2 = L.split_masks(np.where(keep[:, None], times, 0), e[1:3], e[2:4])
    splits = {}
    for split, m in (('train', tr), ('V1', m1 & keep), ('V2', m2 & keep)):
        s = dict(idx=idx[m], hidx=hidx[m], issue=issue[m], turbines=turb[m], times=times[m], truth=truth[m],
                 retrofit=np.zeros(m.sum(), np.float32) if hot_style else None)
        L.check_keys(s['issue'], s['times'])
        if not hot_style:
            s['frozen_gfs'] = g1.nwp_input(np.zeros((m.sum(), 24, 21), np.float32), hourly, s['hidx'])[..., 20:49]
        splits[split] = s
    frozen = dict(nwp_mean=hourly['nwp_mean'], nwp_scale=hourly['nwp_scale'])
    if hot_style:
        frozen['tables'] = dict(hist=hourly['historical'][:, 0], current=hourly['current'][:, :, 0].astype(float),
                                masks=hourly['masks'][:, :, 0], age=hourly['age'].astype(float),
                                ok=hourly['cycle_ok'])
    return dict(farm=name, hot=hot_style, rows=rows, hours=hours, splits=splits, points=paths, frozen=frozen,
                cohort=dict(train=int(tr.sum())), units=np.arange(U), inputs={'synthetic': name}, rated=2050.0,
                hourly=hourly, raw_points=points)


S_TEST = dict(R.SMOKE, mode='smoke', train_issues=10 ** 6, eval_issues=10 ** 6)


@pytest.fixture(scope='module')
def farms(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('points')
    out = {}
    for k, name in enumerate(R.FARMS):
        F = build_farm(name, tmp, seed=k, hot_style=name == 'HoT')
        reader = R.PointReader(F['points'])
        R.attach_gfs(F, reader, S_TEST['delays'])
        reader.close()
        F['reads'] = dict(cycles_read=reader.read, duplicate_members=reader.duplicates, cache=sorted(reader.cache))
        R.bind_d6(F, chunk=997)
        R.finish(F, S_TEST)
        out[name] = F
    return out


# ----------------------------------------------------------------------------- delayed GFS layout
def test_d6_rebuild_matches_real_nwp_input_and_broadcasts(farms):
    F = farms['Kelmarsh']
    assert set(F['binding']) == {'train', 'V1', 'V2'} and all(b['max_abs_diff'] <= 1e-5 for b in F['binding'].values())
    assert '2022010100' not in F['reads']['cache'] and F['reads']['duplicate_members'] > 0
    hk = F['hourly']
    t6 = F['tables'][F['vix']['d6']]
    assert np.array_equal(t6['masks'], hk['masks'][:, :, 0]) and np.array_equal(t6['ok'], hk['cycle_ok'])
    assert np.allclose(np.nan_to_num(t6['hist']), np.nan_to_num(hk['historical'][:, 0]))
    s = F['splits']['V2']
    hist, const = L.standardize_tables(F['tables'], hk['nwp_mean'], hk['nwp_scale'])
    vid = np.full(len(s['issue']), F['vix']['d15'])
    x = L.assemble_gfs(hist, const, s['hidx'], vid)
    assert x.shape == (len(vid), 24, 29)
    assert np.array_equal(x[:, :1, 1:].repeat(24, 1), x[..., 1:])                 # 21..48 broadcast over history
    assert np.array_equal(x[..., 0], hist[vid[:, None], s['hidx']])                # 20: each hour's own cycle
    assert np.all(x[:, :, 27] >= 15)                                               # age at 15 h release
    frozen = g1.nwp_input(np.zeros((len(vid), 24, 21), np.float32), hk, s['hidx'])[..., 20:49]
    rebuilt = L.assemble_gfs(hist, const, s['hidx'], np.zeros(len(vid), int) + F['vix']['d6'])
    assert L.binding_check(frozen, rebuilt) <= 1e-5
    bad = frozen.copy()
    bad[0, 0, 15] = 1 - bad[0, 0, 15]
    with pytest.raises(ValueError, match='masks'):
        L.binding_check(bad, rebuilt)
    G = farms['HoT']                                                               # nwp_hourly route
    assert all(b['max_abs_diff'] <= 1e-5 for b in G['binding'].values()) and 'tables' not in G['frozen']


def test_delayed_cycles_never_future_or_beyond_cutoff():
    hours = np.datetime64('2023-12-25T00', 'h') + np.arange(24 * 6)
    requested = []

    def reader(c):
        requested.append(c)
        return np.full((6, 2), 5.0)
    last = np.datetime64(hours[-1], 'ns')
    t = L.delayed_tables(hours, reader, 15, '2023-12-29T00', last)              # synthetic cutoff inside the axis
    cut = L.hours_int(np.datetime64('2023-12-29T00', 'h'))
    assert requested and max(requested) + 18 < cut
    h = L.hours_int(hours)
    assert np.array_equal(t['age'], h - (h - 15) // 6 * 6) and t['age'].min() >= 15
    late = ((h - 15) // 6 * 6 + 18) >= cut
    assert late.any() and np.all(t['ok'][late] == 0) and np.all(t['masks'][late] == 0)
    lead = t['age'][:, None] + L.OFFSETS
    assert np.all(t['masks'][(lead < 3) | (lead > 18)] == 0) and np.all(np.isnan(t['hist'][t['age'] > 18]))
    with pytest.raises(ValueError, match='after the last authorized issue'):
        L.delayed_tables(hours, reader, 0, '2025-01-01T00', np.datetime64(hours[10], 'ns'))


def test_truncation_states_intersect_structure(farms):
    F = farms['Penmanshiel']
    t = {v: F['tables'][F['vix'][v]] for v in ('d6', 'd15', 'S_D', 'S_Cc')}
    fc15, hs15 = L.structural(t['d15']['age'])
    fc6, hs6 = L.structural(t['d6']['age'])
    assert np.all(t['S_D']['masks'] <= t['d6']['masks']) and np.all(t['S_D']['masks'][~fc15] == 0)
    assert np.all(t['S_Cc']['masks'] <= t['d15']['masks']) and np.all(t['S_Cc']['masks'][~fc6] == 0)
    assert np.array_equal(t['S_D']['age'], t['d6']['age']) and np.array_equal(t['S_Cc']['ok'], t['d15']['ok'])
    assert np.all(np.isnan(t['S_D']['hist'][~hs15]))
    keep = fc15 & (t['d6']['masks'] > 0)
    assert np.array_equal(t['S_D']['current'][keep], t['d6']['current'][keep])
    assert (t['S_D']['masks'].sum() < t['d6']['masks'].sum()) and (t['S_D']['masks'].sum() > 0)


# ----------------------------------------------------------------------------- routing / tree layout
def test_hard_route_uses_issue_known_target_bits():
    assert L.OFFSETS[6:10].tolist() == [1, 2, 3, 4] and L.TARGET_BITS == slice(13 + 6, 13 + 10)
    const = np.zeros((1, 5, 28), np.float32)
    const[0, 2, 13 + 6] = 1                                   # h=1 covered
    const[0, 2, 13 + 8] = 1                                   # h=3 covered
    hidx = np.tile(np.arange(24) - 21, (1, 1))
    hidx[0, -1] = 2
    bits = L.target_bits(const, hidx, np.zeros(1, int))
    assert bits.tolist() == [[True, False, True, False]]
    lug, lu = np.full((1, 4), 10.0), np.full((1, 4), -1.0)
    assert L.route(lug, lu, bits).tolist() == [[10.0, -1.0, 10.0, -1.0]]


def test_tree_matrix_layout(farms):
    F = farms['HoT']
    s = F['splits']['V1']
    sc = L.fit_scaler(F['rows'], F['splits']['train']['idx'][:, -1])
    std = L.apply_scaler(F['rows'], sc)
    hist, const = L.standardize_tables(F['tables'], 4.0, 2.0)
    vid = np.zeros(len(s['issue']), int)
    for info, width in (('L0', 9), ('LU', 21), ('LG', 38), ('LUG', 50)):
        X = L.tree_matrix(std, s['idx'], hist, const, s['hidx'], vid, info, s['turbines'], s['retrofit'])
        assert X.shape == (len(vid), width + 48 + 2)
        assert np.array_equal(X[:, -1], s['turbines']) and np.array_equal(X[:, width:width + 24],
                                                                          std[:, L.POWER][s['idx']])
    assert L.info_mask('LU')[20:49].sum() == 0 and L.info_mask('LG')[8:20].sum() == 0
    with pytest.raises(ValueError, match='Nonfinite'):
        L.tree_matrix(np.full_like(std, np.nan), s['idx'], hist, const, s['hidx'], vid, 'L0', s['turbines'])


# ----------------------------------------------------------------------------- marginals
def test_marginal_quantiles_monotone_pooled_and_missing():
    rng = np.random.default_rng(1)
    n = 120
    issue = np.arange(n) * H
    bank = dict(residual=np.concatenate([rng.normal(0, 10, (n, 4)), rng.normal(0, 30, (30, 4))]),
                turbine=np.concatenate([np.zeros(n, int), np.ones(30, int)]),
                issue=np.concatenate([issue, issue[:30]]),
                available=np.concatenate([issue + 5 * H, issue[:30] + 5 * H])[:, None] + np.zeros((1, 4), int))
    bank['residual'][100:120] = 1e6                          # immature by the cutoff: never used
    cutoff = int(issue[95] + 5 * H)
    point = np.array([[100.0] * 4, [200.0] * 4, [300.0] * 4])
    q, src = L.marginal_quantiles(point, np.array([0, 1, 2]), bank, cutoff)
    assert src[:, 0].tolist() == [0, 1, 1]                   # own >= 40 issues, others pooled
    assert np.all(np.diff(q, axis=-1) >= 0) and np.all(q < 1e5)
    ok = bank['available'][:, 0] <= cutoff
    own = ok & (bank['turbine'] == 0)
    assert np.allclose(q[0, 0], 100 + np.quantile(bank['residual'][own, 0], L.QUANTILES))
    assert np.allclose(q[1, 0], 200 + np.quantile(bank['residual'][ok, 0], L.QUANTILES))
    q2, src2 = L.marginal_quantiles(point, np.array([0, 1, 2]), bank, int(issue[30] + 5 * H))
    assert np.all(src2 == 2) and np.isnan(q2).all()          # < 40 distinct mature issues anywhere -> NA
    assert len(L.QUANTILES) == 13 and tuple(P['step2_inputs']['quantile_levels']) == L.QUANTILES


# ----------------------------------------------------------------------------- shares / bootstrap / gate
def cells_from(rng, n, c, q, a):
    out = np.zeros((n, 4, 5))
    out[..., L.C_] = c + rng.normal(0, 1, (n, 4))
    out[..., L.Q_] = q + rng.normal(0, 1, (n, 4))
    out[..., L.A_] = a + rng.normal(0, 0.2, (n, 4))
    out[..., L.E_] = np.sqrt(np.abs(out[..., L.Q_]))
    out[..., L.D_] = out[..., L.Q_] - out[..., L.C_]
    return out


def boot(**kw):
    return {**P['statistics']['boot'], 'min_valid_draws': 1950, **kw}


def test_contrast_shares_valid_draw_gate_and_dq_rule():
    rng = np.random.default_rng(2)
    days = 60
    origins = np.arange(days * 4) * 6 * H
    n = len(origins)
    low = (cells_from(rng, n, 20, 30, 4), cells_from(rng, n, 15, 25, 3.5))
    high = (cells_from(rng, n, 40, 50, 6), cells_from(rng, n, 25, 35, 4.5))
    res = L.contrast(low, high, origins, boot())
    m = res['raw_mean']
    sa, sb = m['C_a'] / m['Q_a'], m['C_b'] / m['Q_b']
    assert res['shares']['share_rise'] == pytest.approx(sa - sb)
    assert res['shares']['amplification_excess'] == pytest.approx((m['C_a'] - m['C_b']) / (m['Q_a'] - m['Q_b']) - sb)
    assert res['shares']['reduction_excess'] == pytest.approx((m['C_a'] - m['C_u']) / (m['Q_a'] - m['Q_u']) - sa)
    assert res['passes'] is True and res['ci95_7day']['amplify_C'][0] > 0 and res['ci95_8issue'] is not None
    shares = res['ci95_7day']['shares']
    assert all(v['valid_draws'] == 2000 and v['ci'] is not None for v in shares.values())
    assert set(res['share_passes']) == set(L.SHARE_NAMES)
    strict = L.contrast(low, high, origins, boot(min_valid_draws=2001))     # 1950/2000 valid-draw gate
    assert all(v['ci'] is None and v['valid_draws'] == 2000 for v in strict['ci95_7day']['shares'].values())
    assert all(v is None for v in strict['share_passes'].values())
    flat = (cells_from(rng, n, 20, 30, 4), cells_from(rng, n, 15, 25, 3.5))
    same = L.contrast(flat, (cells_from(rng, n, 19.5, 29.5, 4), flat[1]), origins, boot())
    assert same['passes'] is False                                          # no amplification
    assert same['ci95_7day']['shares']['amplification_excess']['ci'] is None   # delta-Q lower bound <= 0
    assert same['ci95_7day']['shares']['amplification_excess']['delta_Q_lower_positive'] is False
    short = L.contrast(low, high, origins // 2, boot())                      # 30 days
    assert short['ci95_7day'] is None and short['passes'] is None            # < 35 populated days
    assert short['ci95_8issue'] is not None
    few = slice(0, 30)
    tiny = L.contrast(tuple(x[few] for x in low), tuple(x[few] for x in high), origins[few] * 40, boot())
    assert tiny['ci95_8issue'] is None                                      # < 40 issues
    nan = (low[0].copy(), low[1])
    nan[0][:5] = np.nan
    assert L.contrast(nan, high, origins, None)['cells'] == (n - 5) * 4
    no_pairs = tuple(np.full_like(x, np.nan) for x in low)
    assert L.contrast(no_pairs, high, origins, boot())['passes'] is None


def test_step2_gate():
    t = lambda tr, de, te=True: dict(truncation=tr, delay=de, templates=te)  # noqa: E731
    both = {b: {'Kelmarsh': t(True, True), 'Penmanshiel': t(True, True), 'HoT': t(False, True)} for b in R.BACKBONES}
    assert L.step2_gate(both, R.BACKBONES)['enter_step2'] is True
    one = copy.deepcopy(both)
    one['TSMixer']['Penmanshiel'] = t(True, False)
    assert L.step2_gate(one, R.BACKBONES)['enter_step2'] is False
    na = copy.deepcopy(both)
    na['TSMixer']['Penmanshiel'] = t(True, None)
    assert L.step2_gate(na, R.BACKBONES)['enter_step2'] is None
    tmpl = copy.deepcopy(both)
    tmpl['LightGBM']['Kelmarsh'] = t(True, True, False)
    assert L.step2_gate(tmpl, R.BACKBONES) == dict(passing_farms=['Penmanshiel'], undecided_farms=['Kelmarsh'],
                                                   enter_step2=None)


def test_step2_templates_need_synchronized_turbines():
    seg = dict(issue=np.array([1, 1, 2, 2]), truth=np.ones((4, 4)))
    src = np.zeros((4, 4), dtype=np.int8)
    q = np.ones((4, 4, len(L.QUANTILES)))
    assert R.complete_paired_margins(seg, src, q)
    src[1, 0] = 2
    assert not R.complete_paired_margins(seg, src, q)
    assert not R.complete_paired_margins(dict(seg, issue=np.arange(4)), src, q)


# ----------------------------------------------------------------------------- shards / json
def test_shards_resume_and_identity(tmp_path):
    ident = dict(protocol='a', settings=dict(delays=(6, 15)))
    sh = L.Shards(tmp_path, ident)
    assert sh.done('predictions/x') is None
    (tmp_path / 'predictions/y.partial').mkdir(parents=True)
    info = sh.commit('predictions/x', lambda d: L.save_npy(d / 'V2@d6.npy', np.ones((3, 4), np.float32)) and None)
    assert sh.done('predictions/x')['files'] == info['files'] and not (tmp_path / 'predictions/x.partial').exists()
    with pytest.raises(ValueError, match='different'):
        L.Shards(tmp_path, dict(ident, protocol='b')).done('predictions/x')
    np.save(tmp_path / 'predictions/x/V2@d6.npy', np.zeros((3, 4), np.float32))
    with pytest.raises(ValueError, match='changed'):
        sh.done('predictions/x')
    (tmp_path / 'predictions/z').mkdir()
    with pytest.raises(ValueError, match='without completion'):
        sh.done('predictions/z')
    L.write_once_json(tmp_path / 'a.json', dict(x=np.int64(3), y=[np.float32(0.5)]))
    L.write_once_json(tmp_path / 'a.json', dict(x=3, y=[0.5]))
    with pytest.raises(ValueError):
        L.write_once_json(tmp_path / 'a.json', dict(x=4, y=[0.5]))
    assert L.jsonable(dict(a=np.nan, b=np.bool_(True), c=np.arange(2))) == dict(a=None, b=True, c=[0, 1])
    assert L.projection(10, 100, 10, 1000, 50)['over'] and not L.projection(10, 100, 10, 100, 50)['over']


# ----------------------------------------------------------------------------- HoT construction windows
def test_reconstruct_construction_windows_from_examples():
    works = {'T01': (pd.Timestamp('2019-05-01', tz='UTC'), pd.Timestamp('2019-06-11', tz='UTC')),
             'T02': (pd.Timestamp('2020-02-03', tz='UTC'), pd.Timestamp('2020-02-05', tz='UTC'))}
    examples = json.loads(json.dumps({u: hot.boundary_examples(a, b) for u, (a, b) in works.items()}))
    assert L.reconstruct_works(examples, hot.boundary_examples) == works
    broken = copy.deepcopy(examples)
    broken['T01'][1]['excluded'] = not broken['T01'][1]['excluded']
    with pytest.raises(ValueError, match='T01'):
        L.reconstruct_works(broken, hot.boundary_examples)
    issue = pd.date_range('2019-04-29', '2019-06-13', freq='h', tz='UTC')
    excluded, retro = hot.window_works(issue, *works['T01'])
    ref_ex, ref_re = hot.window_works(issue, *hot.works_bounds('2019-05-01', '2019-06-10'))
    assert np.array_equal(excluded, ref_ex) and np.array_equal(retro, ref_re)


# ----------------------------------------------------------------------------- end to end with fake backbones
STALE = {'d6': 6, 'd9': 9, 'd12': 12, 'd15': 15, 'd18': 18, 'S_D': 12, 'S_Cc': 15}


def fake_backend(calls):
    def fit(F, item, std, hist, const, scaler, fit_set, tail, evals, folder):
        assert np.isfinite(std[fit_set['idx']]).all() and np.isfinite(std[tail['idx']]).all()
        calls.append(dict(item=item, fit_max=int(fit_set['issue'].max()), tail_min=int(tail['issue'].min()),
                          evals={n: (int(s['issue'].min()), int(s['issue'].max())) for n, s in evals}))
        (folder / 'model.txt').write_text(item['name'], encoding='utf-8')
        preds = {}
        for name, s in evals:
            stale = np.array([STALE[F['variants'][v]] for v in s['vid']], float)
            k = (1 + stale / 6) if item['info'] in ('LG', 'LUG') else np.full(len(stale), 4.0)
            k = k * (0.5 if item['info'] in ('LU', 'LUG') else 1.0)
            u = s['issue'] / H
            common = 80 * np.sin(u * 0.731 + item['seed'])[:, None] * np.ones((1, 4))
            idio = 40 * np.cos(u[:, None] * 1.37 + s['turbines'][:, None] * 2.1 + np.arange(4))
            preds[name] = (s['truth'] + k[:, None] * common + idio).astype(np.float32)
        return preds, dict(fake=True)
    return fit, 'cpu'


def args_for(logs, mode='smoke', **kw):
    base = dict(logs=Path(logs), protocol_sha256=R.PROTOCOL_SHA256, mode=mode, stage='all', backbone='all',
                farms=None, threads=8, device='cpu', run_name=None, smoke_run='smoke', resume=False, allow_dirty=True)
    base.update(kw)
    return types.SimpleNamespace(**base)


def provider(out, farms):
    def get(name):
        F = farms[name]
        F['identity'] = R.run_files(out, F, S_TEST)
        return F
    return get


def test_plan_counts():
    S = R.settings(P, 'formal')
    assert len(R.families(S['delays'])) == 18
    plan = R.shard_plan(S, list(R.FARMS))
    full = [i for i in plan if i['kind'] == 'full']
    assert len(full) * 2 == 324 and len(plan) * 2 - len(full) * 2 == 108
    assert {i['name'] for i in plan if i['kind'] == 'oof'} == {'LG_mix', 'LUG_mix'}


def test_end_to_end_smoke_with_fake_backbones(tmp_path, farms):
    args = args_for(tmp_path)
    out = R.run_dir(tmp_path, P, args)
    ident = R.launch(out, args, S_TEST)
    with pytest.raises(ValueError, match='exists'):
        R.launch(out, args, S_TEST)
    with pytest.raises(ValueError, match='Resume refused'):
        R.launch(out, args_for(tmp_path, resume=True), dict(S_TEST, delays=(6, 9)))
    get = provider(out, farms)
    calls = []
    for backbone in R.BACKBONES:
        R.run_fit(args, P, S_TEST, out, ident, backbone, get, backend=fake_backend(calls))
    per = len(R.shard_plan(S_TEST, list(R.FARMS)))
    assert len(calls) == 2 * per
    for c in calls:                                       # fit < tail start; OOF forecasts only later blocks
        assert c['fit_max'] < c['tail_min']
        if c['item']['kind'] == 'oof':
            F = farms[c['item']['farm']]
            f = F['folds'][c['item']['fold'] - 1]
            assert c['tail_min'] < f['start'] and all(lo >= f['start'] for lo, _ in c['evals'].values())
        else:
            assert all(n.split('@')[0] in R.SPLITS for n in c['evals'])
    R.run_fit(args, P, S_TEST, out, ident, 'LightGBM', get, backend=fake_backend(calls))
    assert len(calls) == 2 * per                          # resume reuses every verified shard
    res = R.run_report(args, P, S_TEST, out, ident, get)
    done = json.loads((out / 'completed.json').read_text(encoding='utf-8'))
    assert done['status'] == 'COMPLETED' and done['code'] == R.code_identity()
    reg = json.loads((out / 'registry.json').read_text(encoding='utf-8'))
    assert done['registry_sha256'] == L.file_sha(out / 'registry.json') and done['entries'] == len(reg)
    assert all(L.file_sha(out / rel) == e['sha256'] for rel, e in reg.items())
    assert any(r.startswith('train_oof/') for r in reg) and any(r.startswith('marginals/') for r in reg)
    v2 = res['farms']['HoT']['backbones']['TSMixer']['splits']['V2']
    assert v2['contrasts']['delay']['ci95_7day'] is not None and isinstance(v2['contrasts']['delay']['passes'], bool)
    assert v2['contrasts']['delay']['mean']['amplify_C'] > 0
    assert set(v2['state_Cc_minus_D_mae']['LG']) == {'D_minus_A', 'Cc_minus_D', 'Cc_minus_D_identical_validity',
                                                     'C_minus_Cc'}
    assert set(v2['route_minus_mix']) == {'d6', 'd15'} and 'partial' in v2['route_minus_mix']['d15']
    assert res['step2_gate']['enter_step2'] in (True, False, None)
    assert (out / 'SUMMARY.md').read_text(encoding='utf-8').startswith('# latency-voi-v1 Step 1')
    with np.load(out / 'marginals/Kelmarsh/LightGBM/2024/LUG_mix_d15.npz') as z:
        assert np.all(z['B1_source'] == 2) and np.isnan(z['B1_quantiles']).all()          # warm-up only
        for g in ('B2', 'B3', 'V1', 'V2'):
            q, src = z[f'{g}_quantiles'], z[f'{g}_source']
            assert (src < 2).any() and np.all(np.diff(q[src < 2], axis=-1) >= 0)
        assert np.allclose(z['V2_residual'], farms['Kelmarsh']['splits']['V2']['truth'] - z['V2_point'])
    with np.load(out / 'marginals/Kelmarsh/keys.npz') as z:
        F = farms['Kelmarsh']
        assert np.array_equal(z['V2_issue'], F['splits']['V2']['issue'])
        assert np.array_equal(z['V2_available'], F['splits']['V2']['times'] + H)
        assert z['V2_scoring_units'].shape == (len(np.unique(F['splits']['V2']['issue'])), len(F['units']))
        assert 'V2_roster_units' not in z and res['issuance_roster']['available'] is False
        assert z['V2_m_d6'].shape == (len(F['splits']['V2']['issue']), 4)
    # formal launch requires this completed smoke of identical code; a tampered prediction stops the report
    formal = R.run_dir(tmp_path, P, args_for(tmp_path, mode='formal'))
    R.launch(formal, args_for(tmp_path, mode='formal'), dict(S_TEST, mode='formal'))
    target = next(out.glob('predictions/Penmanshiel/TSMixer/2024/LG_d6/V2@d6.npy'))
    np.save(target, np.zeros(1, np.float32))
    with pytest.raises(ValueError, match='changed'):
        R.run_report(args, P, S_TEST, out, ident, get)


def test_formal_launch_needs_completed_smoke(tmp_path):
    args = args_for(tmp_path, mode='formal')
    with pytest.raises(ValueError, match='completed smoke'):
        R.launch(R.run_dir(tmp_path, P, args), args, dict(S_TEST, mode='formal'))
    with pytest.raises(ValueError, match='Run name'):
        R.run_dir(tmp_path, P, args_for(tmp_path, mode='formal', run_name='smoke'))


def test_over_budget_keeps_verified_shards(tmp_path, farms):
    args = args_for(tmp_path, farms=['Kelmarsh'])
    out = R.run_dir(tmp_path, P, args)
    ident = R.launch(out, args, S_TEST)
    tight = copy.deepcopy(P)
    tight['budget']['smoke_minutes'] = 1e-9
    calls = []
    with pytest.raises(SystemExit) as stop:
        R.run_fit(args, tight, S_TEST, out, ident, 'LightGBM', provider(out, farms), backend=fake_backend(calls))
    assert stop.value.code == 3 and len(calls) == 1
    record = json.loads((out / 'over_budget.json').read_text(encoding='utf-8'))
    assert record['over'] and record['remaining_shards'] == len(R.shard_plan(S_TEST, ['Kelmarsh'])) - 1
    rel, _ = R.shard_rel('LightGBM', R.shard_plan(S_TEST, ['Kelmarsh'])[0])
    assert (out / rel / 'shard.json').exists()
    assert list((out / 'invocations').glob('LightGBM_*_first_shard.json'))
