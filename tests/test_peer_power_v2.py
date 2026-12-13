import unittest

import numpy as np
import pandas as pd

from scripts import run_peer_power_v2 as v2


XY = np.array([[0., 0.], [0., 1.], [0., -1.], [1., 0.]])


def observations():
    end = np.tile(np.array([70., 100., 20., 60.]), (3, 1))
    return dict(p10=end, w10=end / 10, power=end - [1, 10, 2, 7], wind=end / 10 - 1.)


class TestFront(unittest.TestCase):
    def test_from_convention_and_column_order(self):
        out = v2.peer_features(observations(), XY, np.array([0., 180., 90.]), .5)
        np.testing.assert_allclose(out[0, 0, :4], [60, 7, 40, 10])
        np.testing.assert_allclose(out[:, 0, 4], [40, -40, 0], atol=1e-6)
        np.testing.assert_allclose(out[0, 0, 5:10], [6, 1, 4, 1, 4])

    def test_no_future_or_self_in_peer_statistics(self):
        obs = observations()
        wind = np.array([0., 0., 90.])
        before = v2.peer_features(obs, XY, wind, .5)
        for matrix in obs.values():
            matrix[2] = np.nan
            matrix[0, 0] += 999
        after = v2.peer_features(obs, XY, wind, .5)
        keep = [0, 1, 2, 4, 5, 6, 7, 9]
        np.testing.assert_allclose(before[:2, 0, keep], after[:2, 0, keep], equal_nan=True)

    def test_common_coverage_and_crosswind(self):
        obs = observations()
        obs["w10"][0, 1] = np.nan
        obs["wind"][0, 2] = np.nan
        out = v2.peer_features(obs, XY, np.array([0., 270., np.nan]), .5)
        self.assertTrue(np.isnan(out[0, 0]).all())
        self.assertTrue(np.isnan(out[1:, 0, [4, 9]]).all())
        np.testing.assert_allclose(out[1:, 0, 0], [60., 60.])

    def test_hour_boundary_and_missing_tick(self):
        ticks = pd.DataFrame(dict(time=pd.date_range("2020-12-30 23:00", periods=12,
                                                      freq="10min", tz="UTC"),
                                  power=np.arange(12.), wind=np.arange(12.) + 10, angle=30.))
        ticks.loc[6, "power"] = 9999
        out = v2.aggregate_ticks([ticks])
        self.assertEqual(out.index[0], pd.Timestamp("2020-12-31", tz="UTC"))
        np.testing.assert_allclose(out.iloc[0][["power", "wind", "p10", "w10"]], [2.5, 12.5, 5., 15.])
        out = v2.aggregate_ticks([ticks.drop(5)])
        self.assertTrue(np.isnan(out.iloc[0][["power", "wind", "p10", "w10"]]).all())

    def test_local_binding_rejects_shifted_tick(self):
        pack = dict(x50=np.zeros((1, 24, 50)))
        pack["x50"][0, -1, [6, 7, 0]] = [70., 7., 6.]
        sc = dict(mean=np.zeros(21), scale=np.ones(21))
        idx = np.array([0])
        obs = observations()
        np.testing.assert_array_equal(v2.bind_ticks(pack, idx, idx, obs, sc), [0, 0, 0])
        obs["p10"][0, 0] += 1.
        with self.assertRaisesRegex(ValueError, "differs"):
            v2.bind_ticks(pack, idx, idx, obs, sc)

    def test_year_guard_before_io(self):
        with self.assertRaisesRegex(ValueError, "registered development"):
            v2.hourly_source(None, "HoT", {}, [dict(item=3, farm="HoT", year="2016-2023")],
                             0, v2.i0.hour_stamp("2024-01-01"))
