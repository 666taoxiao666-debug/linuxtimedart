import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import run_peer_power_v6 as m


class TestReliability(unittest.TestCase):
    def setUp(self):
        self.cfg = m.i0.read(m.CONFIG)["gate"]
        self.issue = np.arange(16).astype("datetime64[h]").astype("datetime64[ns]")
        self.cut = "1970-01-01T19"
        self.a = np.full((3, 16, 4), 400.)
        self.b = self.a + 100
        self.y = self.b[0].copy()

    def fit(self):
        return m.calibrate(self.a, self.b, self.y, self.issue, 2000, self.cut, self.cfg)

    def test_smoke(self):
        self.assertTrue(m.smoke(self.cfg)["embargo"])

    def test_last_label_must_be_at_least_one_hour_old(self):
        use = m.eligible(self.issue, self.cut, 1)
        np.testing.assert_array_equal(use, np.arange(16) < 15)
        prior = self.fit()
        self.y[-1] = -10000
        self.a[:, -1] *= -1
        updated = self.fit()
        for key in prior:
            np.testing.assert_array_equal(prior[key], updated[key])
        self.assertAlmostEqual(prior["static"][0, 0, 0], .5 + .5 * 15 / 143)

    def test_bad_clock_and_empty_calibration(self):
        with self.assertRaises(ValueError):
            m.eligible(self.issue, self.cut, 0)
        with self.assertRaises(ValueError):
            m.eligible(self.issue + np.timedelta64(1, "m"), self.cut, 1)
        self.cut = "1970-01-01T04"
        with self.assertRaises(ValueError):
            self.fit()

    def test_one_vote_per_issue_in_cell(self):
        ix = np.array([0, 0, 0, 1, 2])
        weights, n = m.weight_table(ix, np.array([0, 0, 0, 0, 1]), np.array([1, 1, 1, -1, -1]), 3, self.cfg)
        np.testing.assert_array_equal(n, [2, 1, 0])
        np.testing.assert_allclose(weights, [.5, .5 - .5 / 129, .5])

    def test_direction_and_saturation(self):
        ix = np.arange(2000)
        w, _ = m.weight_table(ix, ix % 2, np.where(ix % 2, -1., 1.), 2, self.cfg)
        np.testing.assert_array_equal(w, [.75, .25])

    def test_state_boundaries_and_no_support(self):
        self.a[:] = [0, 180, 1820, 450]
        self.b[:] = [10, 220, 1780, 449]
        labels = m.states(self.a, self.b, 2000, self.cfg)
        np.testing.assert_array_equal(labels[0, 0], [1, 7, 10, 4])
        table = self.fit()
        blank = m.predict(self.b, self.a, table, 2000, self.cfg)
        np.testing.assert_array_equal(blank["dynamic_weight"], .5)

    def test_no_other_rows_seeds_or_leads_in_prediction(self):
        table = self.fit()
        first = m.predict(self.a, self.b, table, 2000, self.cfg)
        for arr in (self.a, self.b):
            arr[:, 1:] += 2300
            arr[1:] *= .2
            arr[:, :, 1:] *= .05
        second = m.predict(self.a, self.b, table, 2000, self.cfg)
        for name in first:
            self.assertEqual(first[name][0, 0, 0], second[name][0, 0, 0])
        self.assertGreater(second["dynamic"][0, 0, 0], 450.)

    def test_per_seed_per_lead_and_swap_symmetry(self):
        self.b[0, :, 1] = 300
        tables = self.fit()
        normal = m.predict(self.a, self.b, tables, 2000, self.cfg)
        self.assertLess(normal["dynamic_weight"][0, 0, 1], .5)
        self.assertGreater(normal["dynamic_weight"][1, 0, 1], .5)
        self.a, self.b = self.b, self.a
        other = m.predict(self.a, self.b, self.fit(), 2000, self.cfg)
        for tag in ("equal", "static", "dynamic"):
            np.testing.assert_allclose(normal[tag], other[tag])

    def test_invalid_inputs_or_tables_stop(self):
        table = self.fit()
        for bad in (self.a[:1], self.a * np.nan, self.a[:, :-1]):
            with self.assertRaises(ValueError):
                m.predict(self.a, bad, table, 2000, self.cfg)
        table["dynamic"][0, 0, 0] = 1
        with self.assertRaises(ValueError):
            m.predict(self.a, self.b, table, 2000, self.cfg)

    def test_load_without_future_truth_then_reject_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            inputs = {}
            rel = "HoT/V2.npz"
            seeds = [2024, 2025, 2026]
            bounds = {"V2": ["1970-01-01", "1970-01-02"]}
            for tag in ("v2", "v4", "v5", "B_vec"):
                store = m.i0.Store(Path(root) / tag)
                fields = dict(issue=self.issue, turbines=np.ones(16), seeds=seeds,
                              horizons=np.arange(1, 5), truth=self.y + int(tag == "v4"))
                if tag in ("v2", "v4"):
                    fields["candidate"] = self.a if tag == "v2" else self.b
                elif tag == "v5":
                    fields.update(m.v5.combine(self.a, self.b, self.b + 2), distance=self.b + 2)
                store.put(rel, **fields)
                inputs[tag] = store.root, store.registry
            args = (inputs, "HoT", "V2", bounds, seeds)
            accessed = []
            original = np.lib.npyio.NpzFile.__getitem__

            def spy(obj, name):
                accessed.append(name)
                return original(obj, name)

            with patch.object(np.lib.npyio.NpzFile, "__getitem__", spy):
                pack, _, seconds = m.load_rows(*args)
            self.assertNotIn("truth", accessed)
            self.assertNotIn("truth", pack)
            self.assertEqual(set(seconds), set(m.PAIRS))
            with self.assertRaisesRegex(ValueError, "Misaligned"):
                m.load_rows(*args, labels=True)
            with self.assertRaisesRegex(ValueError, "scope"):
                m.load_rows(inputs, "HoT", "test", bounds, seeds)
            with self.assertRaisesRegex(ValueError, "cohort"):
                m.load_rows(inputs, "HoT", "V2", {"V2": ["1970-01-01", "1970-01-01T18"]}, seeds)
