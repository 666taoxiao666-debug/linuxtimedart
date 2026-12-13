import unittest

import numpy as np

from scripts import run_peer_power_v7 as m


class TestCommonError(unittest.TestCase):
    def setUp(self):
        self.cfg = m.i0.read(m.CONFIG)
        hours = np.arange(12)
        self.p = dict(issue=hours.astype("datetime64[h]").astype("datetime64[ns]"),
                      age=6+hours%6, cycle_ok=np.ones(12))
        for key, shape in (("oS", (12, 4, 3)), ("gS", (12, 4, 8)), ("oF", (12, 3)), ("gF", (12, 13))):
            self.p[key] = np.full(shape, 4.)
            self.p[key + "_mask"] = np.ones(shape)
        self.p["oS"][:, :, 2] = [4, 7, 9, 50]
        self.p["gS"][:, :, 4] = 5
        self.p["oF"][:, 0] = 6
        self.pred = np.full((3, 12, 4), 1000.)
        self.truth = np.full((12, 4), 1003.)
        self.s = np.full(12, 2.)

    def fit(self):
        return m.calibrate(self.pred, self.s, self.truth, self.p["issue"], "1970-01-01T15", 2000., self.cfg)

    def test_time_axes_and_sign(self):
        self.p["gS"][:, :, 2] = 3
        values, valid = m.signals(self.p, self.cfg)
        self.assertTrue(valid.all())
        for name, expected in dict(trend=2, level=3, observed=4, farm=-2).items():
            np.testing.assert_array_equal(values[name], expected)

    def test_same_station_roster_both_ends(self):
        self.p["oS_mask"][:, 0, 0] = 0
        self.p["gS_mask"][:, 1, 4] = 0
        values, valid = m.signals(self.p, self.cfg)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(values["trend"], (4+45)/2)
        self.p["gS_mask"][:, 2, 2] = 0
        self.assertFalse(m.signals(self.p, self.cfg)[1].any())

    def test_unavailable_falls_back_all_arms(self):
        self.p["oF_mask"][0, 0] = 0
        self.p["cycle_ok"][1] = 0
        self.p["gS"][2, :, 4] = np.nan
        values, valid = m.signals(self.p, self.cfg)
        self.assertFalse(valid[:3].any())
        for value in values.values():
            new = m.apply(self.pred, value, np.full(3, .01), 2000., self.cfg)
            np.testing.assert_array_equal(new[:, :3], self.pred[:, :3])

    def test_ignore_future_slots_and_labels(self):
        original, _ = m.signals(self.p, self.cfg)
        self.p["truth"] = self.truth * 100
        self.p["gS"][:, :, 5:] += 50
        self.p["gF"][:, 5:] -= 30
        self.p["oS"][1:] += 20
        changed, _ = m.signals(self.p, self.cfg)
        for name in m.ARMS:
            self.assertEqual(original[name][0], changed[name][0])

    def test_wrong_cycle_rejected(self):
        self.p["age"][1] += 6
        with self.assertRaisesRegex(ValueError, "delay"):
            m.signals(self.p, self.cfg)

    def test_constrained_optimum_and_embargo(self):
        b = self.fit()
        np.testing.assert_allclose(b, .0015, atol=1e-12)
        self.truth[-1] = -1e6
        np.testing.assert_array_equal(b, self.fit())
        self.truth[:] = 2000
        np.testing.assert_allclose(self.fit(), .02, atol=1e-12)
        self.truth[:] = 0
        np.testing.assert_allclose(self.fit(), -.02, atol=1e-12)

    def test_equal_issue_weight(self):
        self.truth[:8] = 1100
        self.truth[8:] = 950
        self.p["issue"][:8] = self.p["issue"][0]
        self.assertTrue((self.fit() < 0).all())

    def test_cap_and_no_change_without_signal(self):
        self.pred[0] = -2
        self.pred[1] = 2005
        self.s[0] = 0
        y = m.apply(self.pred, self.s * 100, np.full(3, .02), 2000., self.cfg)
        np.testing.assert_array_equal(y[:2], self.pred[:2])
        np.testing.assert_array_equal(y[2, 0], self.pred[2, 0])
        np.testing.assert_array_equal(y[2, 1], [1020., 1040., 1040., 1040.])

    def test_prediction_has_no_other_window_or_seed_dependency(self):
        b = self.fit()
        y = m.apply(self.pred, self.s, b, 2000., self.cfg)
        self.pred[1:] *= .25
        self.s[1:] *= -1
        later = m.apply(self.pred, self.s, b, 2000., self.cfg)
        np.testing.assert_array_equal(y[0, 0], later[0, 0])

    def test_synthetic_smoke(self):
        self.assertTrue(m.smoke(self.cfg)["synthetic_only"])
