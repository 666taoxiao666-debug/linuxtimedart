"""Static tests for scripts/i0_probe.py on synthetic data (numpy / pandas only; no server files, no model).

Plan test points (docs/STAGE_PLAN.md I0, file list): circular error and offset; u / v interpolated before the
direction; exposure under a 90 degree rotation; routing endpoints; development-only refusal; reproducible block
bootstrap.  Plus: lead interpolation and the x50 GFS block identity with prepare_g1_batches / run_x5, chain and
not-estimable precedence (R2-B2), +-delta grouping (R1-B3), replay rules, alarm parsing, interval fallback."""
import hashlib
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from pathlib import Path

import numpy as np

from scripts import i0_probe as i0
from scripts import run_x1 as x1
from scripts import run_x5 as x5
from scripts import run_wjb as w
from scripts import prepare_g1_batches as prep
from tests.test_x5 import statistics_imports

PROTOCOL = x1.read(i0.PROTOCOL)
ST = PROTOCOL['statistics_smoke']
H = np.datetime64('2021-03-01T00', 'h').astype(np.int64)


def from_dir(theta, speed=1.0):
    """u / v of a wind blowing FROM theta (deg)."""
    r = np.radians(theta)
    return -speed * np.sin(r), -speed * np.cos(r)


def uv_store(days=6, seed=0, drop=(), nan=()):
    rng = np.random.default_rng(seed)
    cycles = H + 6 * np.arange(4 * days)
    uv = rng.normal(0, 6, (len(cycles), 6, 2))
    for k in nan:
        uv[k, 2, 0] = np.nan
    keep = np.setdiff1d(np.arange(len(cycles)), drop)
    return i0.UVStore(cycles[keep], uv[keep]), cycles, uv


class Circular(unittest.TestCase):
    def test_circular_error_mean_and_offset(self):
        np.testing.assert_allclose(i0.circ_abs([350, 10, 0, 90], [10, 350, 180, 270]), [20, 20, 180, 180])
        self.assertTrue(np.isnan(i0.circ_abs(np.nan, 3.0)))
        self.assertAlmostEqual(float(i0.circ_mean([350, 10])) % 360, 0.0, places=9)
        self.assertTrue(np.isnan(i0.circ_mean([np.nan, np.nan])))
        rng = np.random.default_rng(1)
        g = rng.uniform(0, 360, 500)
        turbine = (g + 25 + rng.normal(0, 3, 500)) % 360
        off = float(i0.circ_mean(turbine - g))
        self.assertLess(abs(i0.wrap180(off - 25)), 1.0)
        corrected = turbine - off
        self.assertLess(float(np.mean(i0.circ_abs(corrected, g))), 4.0)

    def test_meteorological_direction(self):
        for theta in (0, 45, 90, 180, 270, 359):
            u, v = from_dir(theta, 7.0)
            self.assertAlmostEqual(float(i0.circ_abs(i0.uv_direction(u, v), theta)), 0.0, places=9)
        self.assertAlmostEqual(float(i0.uv_direction(-1.0, 0.0)), 90.0)      # blowing to the west = from the east

    def test_uv_interpolated_before_direction(self):
        """From 350 deg at lead 3 and from 10 deg at lead 6: the vector at lead 4.5 comes from north (0 deg); a linear
        interpolation of the angle would give 180 deg."""
        nodes = np.zeros((1, 6, 2))
        for k, theta in enumerate((350, 10, 10, 10, 10, 10)):
            nodes[0, k] = from_dir(theta, 5.0)
        store = i0.UVStore(np.array([H]), nodes)
        # issue H + 3 at delay 3 reads cycle H with age 3; offset 1.5 -> lead 4.5
        d = i0.gfs_direction(store, np.array([H + 3]), 3, [1.5])
        self.assertLess(float(i0.circ_abs(d[0, 0], 0.0)), 1e-9)
        self.assertGreater(float(i0.circ_abs((350 + 10) / 2, 0.0)), 170)


class Leads(unittest.TestCase):
    def test_lead_interp_matches_prepare(self):
        rng = np.random.default_rng(2)
        nodes = rng.normal(size=(40, 6, 1))
        nodes[3, 2] = np.nan
        nodes[7, 0] = np.nan
        leads = rng.choice(np.r_[np.arange(-2, 26), [4.5, np.nan]], size=(40, 13))
        out, mask = i0.lead_interp(nodes, leads)
        for i in range(40):
            o, m, _ = prep.interpolate_leads(nodes[i], leads[i])
            np.testing.assert_array_equal(mask[i], m[:, 0] > 0)
            np.testing.assert_allclose(out[i, :, 0], o[:, 0], rtol=0, atol=1e-12)

    def test_expected_block_equals_frozen_builder(self):
        """speed = |(u, v)| at the lead nodes rebuilds x50[:, -1, 20:49] of prepare_g1_batches.nwp_input (via
        run_x5.gfs_block) with a missing cycle, a cycle with a missing node, and delays 6 and 12."""
        store, cycles, uv = uv_store(drop=(5,), nan=(9,))
        keep = np.setdiff1d(np.arange(len(cycles)), (5,))
        cache = {x5.cycle_key(np.datetime64(int(c), 'h')): np.hypot(uv[k, :, 0], uv[k, :, 1])[:, None]
                 for k, c in zip(keep, cycles[keep])}
        hours = H + 12 + np.arange(110)
        issue_ns = hours.astype('datetime64[h]').astype('datetime64[ns]')
        mean, scale = 4.65, 2.2
        for delay in (6, 12):
            frozen, _ = x5.gfs_block(issue_ns, cache, delay, mean, scale, '2024-01-01', 1)
            got = i0.expected_block(store, hours, mean, scale, delay)
            np.testing.assert_array_equal(got[:, 14:29], frozen[:, 14:29])
            np.testing.assert_allclose(got[:, :14], frozen[:, :14], rtol=0, atol=1e-5)
            self.assertTrue((frozen[:, 28] == 1).any() and (frozen[:, 28] == 0).any())
            audit = i0.bind_block(frozen, hours, store, mean, scale, delay, 1e-4)
            self.assertEqual(audit['mask_age_flag_mismatch'], 0)
            bad = frozen.copy()
            bad[3, 27] += 6
            with self.assertRaises(ValueError):
                i0.bind_block(bad, hours, store, mean, scale, delay, 1e-4)
            bad = frozen.copy()
            bad[np.flatnonzero(frozen[:, 21] > 0)[0], 8] += 0.01
            with self.assertRaises(ValueError):
                i0.bind_block(bad, hours, store, mean, scale, delay, 1e-4)

    def test_delayed_cycle_matches_x5(self):
        hours = H + np.arange(-30, 60)
        for d in (6, 9, 12, 15, 18):
            np.testing.assert_array_equal(i0.delayed_cycle(hours, d),
                                          x5.delayed_cycle(hours.astype('datetime64[h]'), d).astype(np.int64))


def line_static(rotor=100.0):
    xy = np.array([[0.0, 0.0], [500.0, 0.0], [1000.0, 0.0], [1600.0, 0.0]])
    return dict(xy=xy, rotor=np.full(4, rotor))


class Wake(unittest.TestCase):
    cfg = PROTOCOL['I0B']

    def test_exposure_and_rotation(self):
        static = line_static()
        geos = {n: (b, wt) for n, b, wt in i0.geometries(static, self.cfg, 2)}
        b, wt = geos['true']
        # turbine 2 (x = 1000 m): wind from the west -> turbines 0 (10 D) and 1 (5 D) upstream; turbine 3 is downstream
        self.assertAlmostEqual(float(i0.exposure(np.array([2]), np.array([[270.0]]), b, wt, 15)[0, 0]), 0.1 + 0.2)
        # turbine 3 (x = 1600 m): turbines 0 (16 D) and 1 (11 D) are beyond 10 D, turbine 2 is at 6 D
        self.assertAlmostEqual(float(i0.exposure(np.array([3]), np.array([[270.0]]), b, wt, 15)[0, 0]), 1 / 6)
        # +-15 deg inclusive, 16 deg outside, NaN direction -> NaN
        e = i0.exposure(np.array([1, 1, 1]), np.array([[285.0], [286.0], [np.nan]]), b, wt, 15)
        self.assertAlmostEqual(float(e[0, 0]), 0.2)
        self.assertEqual(float(e[1, 0]), 0.0)
        self.assertTrue(np.isnan(e[2, 0]))
        # rotated layout (x, y) -> (-y, x): the line runs south to north, so the west wind sees no upstream turbine
        rb, rw = geos['rot90']
        self.assertEqual(float(i0.exposure(np.array([2]), np.array([[270.0]]), rb, rw, 15)[0, 0]), 0.0)
        self.assertAlmostEqual(float(i0.exposure(np.array([2]), np.array([[180.0]]), rb, rw, 15)[0, 0]), 0.3)
        # permutations are reproducible (seed 2024) and keep the pair-distance multiset
        again = {n: (b2, w2) for n, b2, w2 in i0.geometries(static, self.cfg, 2)}
        for n in ('perm00', 'perm01'):
            np.testing.assert_array_equal(geos[n][0], again[n][0])
            np.testing.assert_allclose(np.sort(geos[n][1].ravel()), np.sort(wt.ravel()))

    def test_grouping_at_delta_and_skipped_cells(self):
        """R1-B3: |dexp| = delta belongs to its group; a cell with only an entering group is skipped and counted."""
        delta = 0.055
        issue = np.array([0, 0, 1, 1, 1])
        dexp = np.full((5, 4), np.nan)
        e = np.full((5, 4), np.nan)
        dexp[:, 0] = [0.055, 0.2, 0.055, -0.055, -0.01]
        e[:, 0] = [1.0, 3.0, 4.0, 1.0, 9.0]
        s = i0.wake_statistic(dexp, e, issue, delta)
        self.assertEqual((s['issues'], s['cells'], s['one_group']), (1, 1, 1))
        self.assertAlmostEqual(s['S'], 4.0 - 1.0)
        self.assertIsNone(i0.wake_statistic(dexp, e, issue, None)['S'])

    def test_wake_detects_planted_effect(self):
        """Residuals planted on entering turbines: the true layout gives S < 0, the shuffled layouts do not."""
        static = line_static()
        rng = np.random.default_rng(3)
        rows = {}
        for split, n_issue in (('V1', 120), ('V2', 300)):
            issue = np.repeat(np.arange(n_issue) * 3, 4)
            ti = np.tile(np.arange(4), n_issue)
            now = np.repeat(rng.choice([90.0, 270.0], n_issue), 4)
            ahead = np.where(rng.random((4 * n_issue, 1)) < 0.5, now[:, None], (now[:, None] + 180) % 360)
            ahead = np.repeat(ahead, 4, axis=1)
            b, wt = i0.pair_tables(static['xy'], static['rotor'], 10)
            dexp = i0.exposure(ti, ahead, b, wt, 15) - i0.exposure(ti, now[:, None], b, wt, 15)
            e = rng.normal(0, 1, (4 * n_issue, 4)) - 5.0 * dexp
            rows[split] = dict(ti=ti, issue=issue, e=e, t=now, obs=ahead, gfs=ahead)
        geos = i0.geometries(static, self.cfg, 3)
        out, arrays = i0.b_wake(rows, 'obs', geos, self.cfg, ST)
        self.assertIsNone(out['geometries']['rot90']['S'])
        self.assertEqual(out['status'], 'not_estimable')
        self.assertLess(out['geometries']['true']['S'], out['control_min'])
        self.assertEqual(len(arrays['issue_values']), out['geometries']['true']['issues'])


class Chain(unittest.TestCase):
    arms = PROTOCOL['I0B']['arms']

    def test_levels_and_precedence(self):
        self.assertEqual(i0.chain_level(['pass', 'pass', 'not_detected']), (2, 'not_detected'))
        self.assertEqual(i0.chain_level(['pass', 'pass', 'pass']), (3, None))
        self.assertEqual(i0.chain_level(['not_estimable', 'pass', 'pass']), (0, 'not_estimable'))
        # R2-B2 example: K passes B-dir, P not detected, HoT not estimable -> 'level 1 not estimable', no negative
        c = i0.b_conclusion({'Kelmarsh': (1, 'not_detected'), 'Penmanshiel': (0, 'not_detected'),
                             'HoT': (0, 'not_estimable')}, self.arms)
        self.assertEqual((c['k'], c['arms'], c['next_level_not_estimable'], c['valid_negative']), (0, [], True, False))
        self.assertIn('level 1 not estimable', c['text'])
        # two farms not detected at B-dir, one not estimable -> valid negative
        c = i0.b_conclusion({'Kelmarsh': (0, 'not_detected'), 'Penmanshiel': (0, 'not_detected'),
                             'HoT': (0, 'not_estimable')}, self.arms)
        self.assertTrue(c['valid_negative'])
        # k = 2 from two farms; HoT not estimable at level 3 and one level-3 pass -> level 3 not estimable, arms of k = 2
        c = i0.b_conclusion({'Kelmarsh': (3, None), 'Penmanshiel': (2, 'not_detected'), 'HoT': (2, 'not_estimable')},
                            self.arms)
        self.assertEqual((c['k'], c['arms'], c['next_level_not_estimable']), (2, ['B_vec', 'empirical_sector'], True))
        c = i0.b_conclusion({f: (3, None) for f in ('Kelmarsh', 'Penmanshiel', 'HoT')}, self.arms)
        self.assertEqual(c['k'], 3)
        self.assertNotIn('next_level', c)

    def test_b_dir_gate(self):
        rng = np.random.default_rng(4)
        n = 600
        theta_t = rng.uniform(0, 360, n)
        turn = rng.choice([0.0, 60.0], n)
        theta_th = np.stack([(theta_t + turn * (h + 1) / 4) % 360 for h in range(4)], 1)
        gfs = (theta_th + rng.normal(0, 5, theta_th.shape)) % 360
        r = i0.b_dir(theta_t, theta_th, gfs, PROTOCOL['I0B'], ST)
        self.assertEqual(r['status'], 'pass')
        self.assertEqual(r['gate']['h'], 4)
        self.assertLess(r['gate']['ci95_high'], 0)
        few = i0.b_dir(theta_t[:10], theta_th[:10], gfs[:10], PROTOCOL['I0B'], ST)
        self.assertEqual(few['status'], 'not_estimable')


class Statistics(unittest.TestCase):
    def test_block_ci_reproducible_and_x5_identical(self):
        from utils.paired_forecast_statistics import moving_block_bootstrap_ratio
        v = np.random.default_rng(5).normal(0.2, 1, 300)
        a, b = i0.block_ci(v, ST), i0.block_ci(v, ST)
        self.assertEqual(a, b)
        r = moving_block_bootstrap_ratio(v, np.ones_like(v), block_length=8, replicates=ST['replicates'], seed=2024)
        self.assertEqual((a['estimate'], a['ci95_low'], a['ci95_high']),
                         (r['mean_gain_kw'], r['ci95_low_kw'], r['ci95_high_kw']))
        self.assertIsNone(i0.block_ci(v[:1], ST)['ci95_low'])

    def test_winkler_and_fallback(self):
        np.testing.assert_allclose(i0.winkler(np.array([1.0, 1.0]), np.array([0.5, 2.0]), 0.1), [2.0, 2.0 + 20 * 1.0])
        cfg = dict(interval_level=0.9, quantile_method='higher', min_cell_issues=40)
        n = 200
        issue = np.arange(n)
        fine = np.where(issue < 10, 1, 2)            # group 1 has 10 issues -> falls back
        coarse = np.zeros(n, int)
        ae = np.r_[np.full(10, 100.0), np.arange(190, dtype=float)]
        fit = np.ones(n, bool)
        scale, used = i0.fallback_scales([fine, coarse], fit, ae, issue, np.ones(n, bool), cfg)
        np.testing.assert_array_equal(used[:10], 1)
        np.testing.assert_array_equal(used[10:], 0)
        self.assertEqual(scale[0], np.quantile(ae, 0.9, method='higher'))
        self.assertEqual(scale[50], np.quantile(ae[10:], 0.9, method='higher'))

    def test_permute_blocks_within_layer(self):
        rng = np.random.default_rng(6)
        issue = np.repeat(np.arange(64), 2)
        layer = np.tile([0, 1], 64)
        values = np.arange(128, dtype=float)
        active = np.ones(128, bool)
        p = i0.permute_blocks(values, layer, active, issue, np.random.default_rng(2024), 8)
        q = i0.permute_blocks(values, layer, active, issue, np.random.default_rng(2024), 8)
        np.testing.assert_array_equal(p, q)
        for lk in (0, 1):
            np.testing.assert_array_equal(np.sort(p[layer == lk]), np.sort(values[layer == lk]))
        self.assertFalse(np.array_equal(p, values))
        del rng


def c_case(tmp):
    """Synthetic V2 of one farm at delays 6 / 12 / 15 through c_farm (wjb.compare)."""
    rng = np.random.default_rng(7)
    n = 480
    truth = rng.uniform(0, 2000, (n, 4))
    issue = (np.datetime64('2021-07-01T00', 'h') + np.arange(n).astype('timedelta64[h]')).astype('datetime64[ns]')
    LU = truth + rng.normal(0, 200, (n, 4))
    cfg = dict(PROTOCOL['I0C'], delays=[6, 12, 15])
    x5p, blocks = {}, {}
    for d in cfg['delays']:
        m = np.ones((n, 4), bool) if d == 6 else (np.arange(4)[None, :] < (rng.integers(0, 5, n)[:, None]))
        blk = np.zeros((n, 29), np.float32)
        blk[:, 20:24] = m
        blocks[d] = blk
        x5p['LUG_d6', d] = np.where(m, truth + rng.normal(0, 80, (n, 4)), truth + rng.normal(0, 400, (n, 4)))
        x5p['LG_d6', d] = x5p['LUG_d6', d] + rng.normal(0, 50, (n, 4))
        x5p['LUG_mix', d] = truth + rng.normal(0, 150, (n, 4))
        x5p['LUG_same', d] = truth + rng.normal(0, 120, (n, 4))
    sub = dict(truth=truth, issue=issue)
    with statistics_imports():
        rec = i0.c_farm('Kelmarsh', sub, {'LU': LU}, x5p, np.ones(n, bool), blocks, cfg, ST, 2, i0.Store(tmp),
                        w.compare)
    with np.load(Path(tmp) / 'C/Kelmarsh_rows.npz') as z:
        rows = {k: z[k] for k in z.files}
    return rec, rows, n


class Routing(unittest.TestCase):
    def test_missing_d_calibration(self):
        n = 480
        rows = dict(issue=np.arange(n) * i0.NS_PER_HOUR, route=np.ones((n, 4)), truth=np.full((n, 4), 2.),
                    m=np.zeros((n, 4), bool), D=np.ones((n, 4)), partial=np.zeros(n, bool), d=np.full(n, 12))
        for expected_missing in ([], [4]):
            if expected_missing:
                rows['m'][:, :3] = True
                rows['m'][n // 2:, 3] = True
                rows['partial'] = rows['m'].sum(1) == 3
            rec = i0.interval_eval(rows, PROTOCOL['I0C'], ST, 1, np.random.default_rng(2024))
            self.assertEqual(rec['baseline_only_horizons'], expected_missing)
            self.assertEqual(rec['status'], 'not_estimable')
            self.assertTrue(rec['states'])

    def test_routing_endpoints_and_intervals(self):
        """Full coverage rows equal LUG_d6@d and outage rows equal LU; the whole-window fallback equals LU on the
        partial union (reported, not a gain); interval evaluation runs with its fallbacks."""
        with tempfile.TemporaryDirectory() as tmp:
            rec, rows, n = c_case(tmp)
        cover = rows['m'].sum(1)
        np.testing.assert_array_equal(rows['route'][cover == 4], rows['LUG6'][cover == 4])
        np.testing.assert_array_equal(rows['route'][cover == 0], rows['LU'][cover == 0])
        self.assertEqual(sum(v['rows'] for v in rec['frequencies']['6'].values()), n)
        self.assertEqual(rec['frequencies']['6']['4']['rows'], n)
        c = rec['routing']['comparisons']
        self.assertEqual((c['whole_window_fallback']['gain'], c['whole_window_fallback']['ci95_low']),
                         (c['LU']['gain'], c['LU']['ci95_low']))
        self.assertEqual(rec['routing']['partial_outside_planned_delays'], [])
        self.assertIn(rec['routing']['status'], ('pass', 'not_detected'))
        iv = rec['intervals']
        self.assertEqual(len(iv['permutation_gains']), 2)
        self.assertIn(iv['status'], ('pass', 'not_detected', 'not_estimable'))
        self.assertTrue(all(0 <= s['base_coverage'] <= 1 for s in iv['states']))


class Directions(unittest.TestCase):
    cfg = PROTOCOL['I0B']

    def packs(self, theta):
        mean, scale = np.zeros(21), np.ones(21)
        mean[2], scale[2], mean[3], scale[3] = 0.1, 0.7, -0.2, 0.6
        out = {}
        for split, start in (('train', 30), ('V1', 200)):
            issue_h, turbines = [], []
            for t in range(3):
                for k in range(start + t, start + 120, 3):
                    issue_h.append(H + k)
                    turbines.append(t)
            issue_h, turbines = np.array(issue_h), np.array(turbines)
            hrs = issue_h[:, None] + np.arange(-23, 1)[None, :]
            th = np.radians(theta[hrs - H, turbines[:, None]])
            x50 = np.zeros((len(issue_h), 24, 50), np.float32)
            x50[:, :, 2] = (np.sin(th) - mean[2]) / scale[2]
            x50[:, :, 3] = (np.cos(th) - mean[3]) / scale[3]
            out[split] = dict(issue=(issue_h.astype('datetime64[h]')).astype('datetime64[ns]'), turbines=turbines,
                              x50=x50, truth=np.zeros((len(issue_h), 4)))
        return out, dict(mean=mean, scale=scale)

    def test_direction_table_and_duplicates(self):
        theta = (np.arange(400)[:, None] * 7.0 + np.arange(3)[None, :] * 40.0) % 360
        packs, scaler = self.packs(theta)
        tab = i0.direction_table(packs, lambda t: np.asarray(t), 3, scaler, self.cfg)
        ok = np.isfinite(tab['theta'])
        hrs = tab['h0'] + np.arange(tab['theta'].shape[0]) - H
        expect = theta[hrs]
        self.assertGreater(ok.sum(), 500)
        self.assertLess(float(np.nanmax(i0.circ_abs(tab['theta'], expect))), 1e-3)
        self.assertTrue(tab['train'].any() and not tab['train'].all())
        packs['V1']['x50'][5, 3, 2] += 0.5       # an overlapping window disagrees
        with self.assertRaises(ValueError):
            i0.direction_table(packs, lambda t: np.asarray(t), 3, scaler, self.cfg)
        packs, scaler = self.packs(theta)
        packs['V1']['x50'][:, :, 2] *= 3         # not a unit sin / cos pair
        packs['train']['x50'][:, :, 2] *= 3
        with self.assertRaises(ValueError):
            i0.direction_table(packs, lambda t: np.asarray(t), 3, scaler, self.cfg)

    def test_farm_direction_needs_half_the_turbines(self):
        corrected = np.array([[10.0, 20.0, np.nan, np.nan], [10.0, np.nan, np.nan, np.nan]])
        out = i0.farm_direction(corrected, 0.5, 4)
        self.assertAlmostEqual(float(out[0]), 15.0, places=9)
        self.assertTrue(np.isnan(out[1]))


def write_zip(path, members):
    with zipfile.ZipFile(path, 'w') as z:
        for name, text in members.items():
            z.writestr(name, text)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


STATUS_HEADER = ('Timestamp start,Timestamp end,Duration,Status,Code,Message,Comment,Service contract category,'
                 'IEC category')


class Alarms(unittest.TestCase):
    dev_end = i0.ns_stamp('2022-01-01')

    def cfg(self, tmp, members, farm='Kelmarsh', fmt='status', member=r'(^|/)Status_Kelmarsh_(\d+)_[^/]*\.csv$'):
        sha = write_zip(Path(tmp) / 'arch_2021.zip', members)
        cfg = dict(PROTOCOL['I0A'])
        cfg['archives'] = {farm: dict(dir='.', files={'arch_2021.zip': sha}, member=member, format=fmt)}
        return cfg

    def test_status_parse_clip_and_counts(self):
        rows = ['2021-01-01 10:00:00,2021-01-01 12:00:00,02:00:00,Stop,100,m,,c,i',
                '2021-01-01 11:30:00,,,Warning,200,m,,c,i',
                '2021-12-31 23:00:00,2022-01-02 00:00:00,,Stop,100,m,,c,i',
                '2022-01-05 00:00:00,2022-01-06 00:00:00,,Stop,100,m,,c,i',
                '2021-01-02 00:00:00,2021-01-01 00:00:00,,Stop,100,m,,c,i']
        text = '# Kelmarsh export\n# Turbine: Kelmarsh 2\n# ' + STATUS_HEADER + '\n' + '\n'.join(rows) + '\n'
        static = dict(station=None, number=np.array([1, 2]), ids=np.array([1, 2]))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.cfg(tmp, {'x/Status_Kelmarsh_2_2021-01-01_-_2022-01-01_1.csv': text, 'x/readme.txt': 'n'})
            recs, info = i0.alarm_records(tmp, 'Kelmarsh', cfg, static, self.dev_end, None)
        self.assertEqual((info['after_dev_end_dropped'], info['clipped_to_dev_end'], info['end_before_start_dropped']),
                         (1, 1, 1))
        self.assertEqual((info['records'], info['with_end'], info['without_end']), (3, 2, 1))
        np.testing.assert_array_equal(recs['tid'], 2)
        self.assertEqual(int(recs['end'].max()), self.dev_end)

    def test_kelmarsh_dash_end_is_an_unfinished_event(self):
        text = '# ' + STATUS_HEADER + '\n2021-01-01 10:00:00, - ,,Warning,200,m,,c,i\n'
        static = dict(station=None, number=np.array([2]), ids=np.array([2]))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.cfg(tmp, {'Status_Kelmarsh_2_a.csv': text})
            recs, info = i0.alarm_records(tmp, 'Kelmarsh', cfg, static, self.dev_end, None)
            self.assertEqual((info['records'], info['with_end'], info['without_end']), (1, 0, 1))
            np.testing.assert_array_equal(recs['has_end'], [False])
            cfg = self.cfg(tmp, {'Status_Kelmarsh_2_a.csv': text.replace(' - ', 'not-a-date')})
            with self.assertRaises(ValueError):
                i0.alarm_records(tmp, 'Kelmarsh', cfg, static, self.dev_end, None)

    def test_forbidden_receive_column_and_alarmlog(self):
        text = '# ' + STATUS_HEADER + ',Time received\n2021-01-01 10:00:00,,,,1,,,,,2021-01-01 10:01:00\n'
        static = dict(station=None, number=np.array([1]), ids=np.array([1]))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.cfg(tmp, {'Status_Kelmarsh_1_a.csv': text})
            with self.assertRaises(ValueError):
                i0.alarm_records(tmp, 'Kelmarsh', cfg, static, self.dev_end, None)
        log = 'TimeOn,TimeOff,StationNr,Alarmcode\n2021-03-01T10:00:00,2021-03-01T11:00:00,2304510,7\n' \
              '2021-03-01T12:00:00,,2304511,9\n2021-03-01T12:00:00,,99,9\n'
        static = dict(station=np.array([2304510, 2304511]), number=np.array([1, 2]), ids=np.array([0, 1]))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.cfg(tmp, {'2021/tblAlarmLog_2021_03.csv': log}, farm='HoT', fmt='alarmlog',
                           member=r'(^|/)tblAlarmLog_(\d{4})_(\d{2})\.csv$')
            recs, info = i0.alarm_records(tmp, 'HoT', cfg, static, self.dev_end, None)
        self.assertEqual(info['unknown_turbine_rows'], 1)
        np.testing.assert_array_equal(recs['tid'], [0, 1])
        np.testing.assert_array_equal(recs['has_end'], [True, False])

    def test_replay_rules(self):
        h = i0.NS_PER_HOUR
        win = dict(issue=np.array([10, 11, 12, 13, 20, 11]) * h, tid=np.array([1, 1, 1, 1, 1, 2]))
        err = np.ones((6, 4))
        err[4] = 3.0
        recs = dict(tid=np.array([1, 1, 1]), start=np.array([10, 11, 19]) * h, end=np.array([12, 11, 0]) * h,
                    has_end=np.array([True, True, False]), code=np.array(['a', 'b', 'c'], object))
        unseen = np.array([False, False, True])
        dev_end = 30 * h
        closed, act_c, _ = i0.ue_rule(win, err, recs, unseen, h, 'closed_only', dev_end, 0.01)
        literal, act_l, ep = i0.ue_rule(win, err, recs, unseen, h, 'plan_literal', dev_end, 0.01)
        np.testing.assert_array_equal(act_c, [False, True, True, False, False, False])   # start + L <= t < end + L
        np.testing.assert_array_equal(act_l, [False, True, True, False, True, False])    # open record until dev_end
        self.assertAlmostEqual(closed['U_E'], 8 / 32)
        self.assertAlmostEqual(literal['U_E'], 20 / 32)
        self.assertEqual((closed['independent_events'], literal['independent_events']), (1, 2))
        self.assertAlmostEqual(literal['U_E_without_largest_event'], 8 / 32)
        self.assertAlmostEqual(literal['unseen_code_window_share'], 1 / 3)
        self.assertEqual(closed['records'], 2)
        self.assertEqual(len(np.unique(ep[act_l])), 2)


class Protocol(unittest.TestCase):
    def test_cross_boundary_alarm_sources_are_skipped_before_loading(self):
        from types import SimpleNamespace
        args = SimpleNamespace(smoke=True)
        with tempfile.TemporaryDirectory() as tmp, patch.object(w, 'References'), patch.object(w, 'guard_controls'), \
                patch('scripts.run_x2.farms', return_value={'HoT': {}, 'Penmanshiel': {}}), \
                patch.object(w, 'load_dev') as load, patch.object(i0, 'alarm_records') as archives, \
                patch.object(i0, 'finish') as finish:
            i0.mode_A(args, PROTOCOL, Path(tmp), i0.Clock(PROTOCOL, 'A'))
            load.assert_not_called()
            archives.assert_not_called()
            farms = finish.call_args.args[2]['farms']
            self.assertEqual([r['mode'] for r in farms.values()], ['not_estimable'] * 2)
            self.assertTrue(all(r['rules'] == {} for r in farms.values()))

    def test_development_only(self):
        wjb = w.read(w.PROTOCOL)
        self.assertEqual(PROTOCOL['splits'], wjb['splits'])
        self.assertEqual(PROTOCOL['splits'], x1.read(i0.ROOT / 'configs/x2_protocol.json')['splits'])
        self.assertEqual(PROTOCOL['references']['x2_cohorts'], wjb['references']['x2_cohorts'])
        for farm, a in PROTOCOL['I0A']['archives'].items():
            end_year = int(PROTOCOL['dev_end'][farm][:4])
            years = {int(__import__('re').search(r'(20\d\d)', n).group(1)) for n in a['files']}
            self.assertLess(max(years), end_year, farm)
            self.assertEqual(PROTOCOL['splits'][farm]['V2'][1], PROTOCOL['dev_end'][farm])
        self.assertEqual(PROTOCOL['gfs']['cutoff'], '2024-01-01T00')
        dates = [d for f in PROTOCOL['farms'] for s in ('V1', 'V2') for d in PROTOCOL['splits'][f][s]]
        dates += list(PROTOCOL['dev_end'].values()) + list(PROTOCOL['gfs']['first_cycle'].values())
        self.assertLessEqual(max(dates), '2024-01-01')              # no test, sealed or 2026 period
        before = (x1.paths, x1.load_pack)
        with w.dev_only():
            self.assertEqual(set(w.guard_controls().values()), {'refused'})
            with self.assertRaises(RuntimeError):
                x1.load_pack(Path('G2/x/sealed_prep/test.npz'))
        self.assertEqual((x1.paths, x1.load_pack), before)

    def test_static_ids(self):
        import pandas as pd
        df = pd.DataFrame({'Turbine Name': [f'T{k:02d}' for k in (3, 1, 2)], 'Station ID': [13, 11, 12],
                           'Latitude': [57.0, 57.1, 57.2], 'Longitude': [-3.0, -3.1, -3.2],
                           'Rotor Diameter (m)': [82, 82, 82]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'meta.csv'
            df.to_csv(path, index=False)
            proto = dict(static=dict(columns=PROTOCOL['static']['columns'],
                                     HoT=dict(PROTOCOL['static']['HoT'], path='meta.csv', n_turbines=3,
                                              sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
            s = i0.static_table(tmp, 'HoT', proto)
        np.testing.assert_array_equal(s['ids'], [2, 0, 1])          # rank of the sorted names (prepare_hot_dev units)
        np.testing.assert_array_equal(i0.static_index(s['ids'], [0, 1, 2]), [1, 2, 0])
        np.testing.assert_allclose(s['centre_all_rows'], [57.1, -3.1])
        np.testing.assert_allclose(s['xy'].mean(0), 0, atol=1e-6)
        with self.assertRaises(ValueError):
            i0.static_index(s['ids'], [5])

    def test_over_budget(self):
        clock = i0.Clock(dict(budget_minutes=dict(B=0.0, stop_factor=2)), 'B')
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(i0.OverBudget):
            clock.t0 -= 1.0
            clock.check(Path(tmp), 'test')



def b_case(tmp, seed=8):
    """Synthetic K-like farm (3 x 3 grid, 4 D spacing, every turbine at every 3-hourly issue): a turning farm
    direction, constant nacelle offsets, GFS u / v that forecast the turning, packs whose x50 GFS block is the frozen
    builder's (so the binding passes)."""
    rng = np.random.default_rng(seed)
    n_h = 24 * 130
    h0 = H - 48
    farm = np.cumsum(rng.normal(0, 14, n_h)) % 360
    nt = 9
    offsets = np.array([0.0, 12.0, -8.0, 25.0, 3.0, -15.0, 7.0, 18.0, -4.0])
    turb = (farm[:, None] + offsets[None, :] + rng.normal(0, 2, (n_h, nt))) % 360
    cycles = h0 + 6 * np.arange(n_h // 6 - 4)
    uv = np.zeros((len(cycles), 6, 2))
    for k, c in enumerate(cycles):
        th = farm[c - h0 + i0.LEADS.astype(int)] + rng.normal(0, 3, 6)
        uv[k, :, 0], uv[k, :, 1] = from_dir(th, 8.0)
    store = i0.UVStore(cycles, uv)
    scaler = dict(mean=np.zeros(21), scale=np.ones(21), nwp_mean=6.0, nwp_scale=2.5)
    grid = np.array([(x, y) for y in (-400.0, 0.0, 400.0) for x in (-400.0, 0.0, 400.0)])
    static = dict(ids=np.arange(1, nt + 1), rotor=np.full(nt, 100.0), path='synthetic', xy=grid)
    packs, lug = {}, {}
    for split, (a, b) in (('train', (40, 1400)), ('V1', (1400, 2200)), ('V2', (2200, n_h - 40))):
        ih, tid = [], []
        for t in range(nt):
            for k in range(a, b, 3):
                ih.append(h0 + k)
                tid.append(t + 1)
        ih, tid = np.array(ih), np.array(tid)
        hrs = ih[:, None] + np.arange(-23, 1)[None, :]
        th = np.radians(turb[hrs - h0, tid[:, None] - 1])
        x50 = np.zeros((len(ih), 24, 50), np.float32)
        x50[:, :, 2], x50[:, :, 3] = np.sin(th), np.cos(th)
        x50[:, -1, 20:49] = i0.expected_block(store, ih, scaler['nwp_mean'], scaler['nwp_scale'], 6)
        truth = rng.uniform(0, 2000, (len(ih), 4))
        packs[split] = dict(issue=ih.astype('datetime64[h]').astype('datetime64[ns]'), turbines=tid, x50=x50,
                            truth=truth)
        lug[split] = truth + rng.normal(0, 100, truth.shape)
    rec = i0.b_farm('Kelmarsh', {k: v for k, v in packs.items()}, {k: lug[k] for k in ('V1', 'V2')}, store, static,
                    scaler, PROTOCOL['I0B'], ST, 2, i0.Store(tmp))
    return rec, offsets


class Pipeline(unittest.TestCase):
    def test_b_farm_end_to_end_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec, offsets = b_case(tmp)
            self.assertEqual({b['mask_age_flag_mismatch'] for b in rec['binding'].values()}, {0})
            got = np.asarray(rec['direction']['offsets_deg'], float)
            # offsets are relative to GFS: their differences recover the planted nacelle offsets
            self.assertLess(float(np.max(i0.circ_abs(got - got[0], offsets - offsets[0]))), 2.0)
            self.assertEqual(rec['dir']['status'], 'pass')
            self.assertGreaterEqual(rec['level'], 1)
            self.assertIn(rec['wake']['gfs']['status'], ('pass', 'not_detected', 'not_estimable'))
            self.assertEqual(len(rec['wake']['obs']['geometries']), 4)          # true, rot90, 2 permutations
            self.assertTrue((Path(tmp) / 'B/Kelmarsh_dir.npz').exists())
            c_rec, _, _ = c_case(tmp)
        h = i0.NS_PER_HOUR
        win = dict(issue=np.arange(30) * h, tid=np.zeros(30, np.int64))
        recs = dict(tid=np.zeros(2, np.int64), start=np.array([2, 20]) * h, end=np.array([5, 0]) * h,
                    has_end=np.array([True, False]), code=np.array(['a', 'b'], object))
        rules = {r: i0.ue_rule(win, np.ones((30, 4)), recs, np.array([False, True]), h, r, 40 * h, 0.01)[0]
                 for r in PROTOCOL['I0A']['replay_rules']}
        res = dict(commit='abc', smoke=True, statistics=ST, modes=dict(uv='completed', B='completed', C='completed',
                                                                        A='over_budget'),
                   B=dict(farms={'Kelmarsh': rec}, conclusion=i0.b_conclusion({'Kelmarsh': (rec['level'], rec['stop'])},
                                                                            PROTOCOL['I0B']['arms'])),
                   C=dict(farms={'Kelmarsh': c_rec}, routing=dict(passing_farms=0, promoted=False),
                          intervals=dict(passing_farms=0, promoted=False)),
                   A=dict(farms={'Kelmarsh': dict(rules=rules)},
                          gate=dict(realtime_gate_closed=True, reason='missing visibility')))
        with tempfile.TemporaryDirectory() as tmp:
            i0.save(Path(tmp) / 'r.json', res)                          # JSON-safe (NaN -> null, numpy -> Python)
            back = x1.read(Path(tmp) / 'r.json')
        text = i0.summary_md(back)
        for part in ('I0-B', 'I0-C', 'I0-A', 'plan_literal', 'closed_only', 'Kelmarsh'):
            self.assertIn(part, text)

if __name__ == '__main__':
    unittest.main()
