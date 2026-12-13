import unittest

import numpy as np

from scripts import run_peer_power_v5 as v5


class TestBlend(unittest.TestCase):
    def test_all_leads_equal_weights_and_cyclic_pairs(self):
        second = np.arange(36.).reshape(3, 3, 4)
        fourth = second + [2, -2, 4, -4]
        result = v5.combine(second, fourth, second + 6)
        np.testing.assert_array_equal(result["candidate"], second + [1, -1, 2, -2])
        np.testing.assert_array_equal(result["no_time"], second + 3)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            np.testing.assert_array_equal(result["two_seeds"][i], (second[i] + second[j]) / 2)

    def test_no_other_window_or_control_in_candidate(self):
        second = np.ones((3, 8, 4))
        fourth = second * 3
        second[:, 1:] = 50
        out = v5.combine(second, fourth, np.zeros_like(fourth))
        np.testing.assert_array_equal(out["candidate"][:, 0], 2)

    def test_no_broadcast_or_invalid_predictions(self):
        values = np.ones((3, 2, 4))
        for bad in (values[:1], values[:, :1], values * np.nan):
            with self.assertRaises(ValueError):
                v5.combine(values, bad, values)

    def test_same_geometry_but_no_speed_conversion(self):
        xy = np.array([[0., 0.], [0., 2000.]])
        obs = dict(power=np.array([[100., 400.]] * 2), wind=np.array([[6., 8.], [12., 16.]]))
        obs.update(p10=obs["power"], w10=obs["wind"])
        dist = v5.distance_features(obs, xy, [0., 0.], .5)
        timed = v5.v4.arrival_features(obs, xy, [0., 0.], .5)
        np.testing.assert_allclose(dist[:, 0], [[2., 600., 4.], [2., 600., 8.]])
        np.testing.assert_allclose(timed[:, 0, 0], [250 / 60, 125 / 60])
        np.testing.assert_array_equal(np.isfinite(dist), np.isfinite(timed))

    def test_same_missingness_and_no_lookahead(self):
        xy = np.array([[0., 0.], [50., 1000.], [-200., -800.], [100., 0.]])
        gen = np.random.default_rng(2024)
        obs = {name: gen.uniform(1., 10., (7, 4)) for name in ("power", "wind", "w10", "p10")}
        obs["w10"][1, 2:] = np.nan
        obs["w10"][2, 0] = 0.
        directions = [0., 30., np.nan, 180., 0., 90., 8.]
        out = v5.distance_features(obs, xy, directions, .5)
        timed = v5.v4.arrival_features(obs, xy, directions, .5)
        np.testing.assert_array_equal(np.isfinite(out), np.isfinite(timed))
        for values in obs.values():
            values[4:] = np.nan
        after = v5.distance_features(obs, xy, directions, .5)
        np.testing.assert_array_equal(out[:4], after[:4])
