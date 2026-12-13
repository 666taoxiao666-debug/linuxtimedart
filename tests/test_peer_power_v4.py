import hashlib
import unittest

import numpy as np

from scripts import run_peer_power_v4 as v4


def obs_for(speed, power):
    p = np.asarray(power, float)
    w = np.asarray(speed, float)
    return dict(power=p.copy(), wind=w.copy(), p10=p, w10=w)


class TestArrival(unittest.TestCase):
    def test_two_kilometres_and_speed_scaling(self):
        # From north, 2000 m, 8 m/s. Only 250 of the last 600 seconds
        # have yet to reach target 0. Weighting must not cancel this.
        xy = np.array([[0., 0.], [0., 2000.]])
        obs = obs_for([[6, 8], [14, 16]], [[120, 480], [120, 480]])
        out = v4.arrival_features(obs, xy, np.zeros(2), .5)
        np.testing.assert_allclose(out[:, 0], [[250/60, 25, 500/3600],
                                               [125/60, 12.5, 250/3600]], rtol=1e-6)
        self.assertTrue(np.isnan(out[:, 1]).all())

    def test_projection_east_west_and_crosswind(self):
        xy = np.array([[0., 0.], [800., 600.]])
        obs = obs_for([[8, 8]] * 3, [[100, 460]] * 3)
        out = v4.arrival_features(obs, xy, [90., 270., 143.130102354156], .5)
        np.testing.assert_allclose(out[0, 0], [100/60, 10., 0.])
        np.testing.assert_allclose(out[1, 1], [100/60, -10., 0.])
        self.assertTrue(np.isnan(out[2]).all())

    def test_both_edges_of_one_hour_overlap(self):
        xy = np.array([[0., 0.], [0., 3900.]])
        obs = obs_for([[9, 6.5], [9, 1.], [9, .5]], [[40, 400]] * 3)
        out = v4.arrival_features(obs, xy, np.zeros(3), .5)
        np.testing.assert_allclose(out[:, 0, :2], [[10., 60.], [5., 30.], [0., 0.]])

    def test_no_speed_or_no_direction(self):
        xy = np.array([[0., 0.], [0., 600.]])
        obs = obs_for([[8, 0], [8, -1], [8, 8]], [[10, 20]] * 3)
        out = v4.arrival_features(obs, xy, [0., 0., np.nan], .5)
        self.assertTrue(np.isnan(out[:, 0]).all())

    def test_uses_only_issue_time_peers_and_leaves_target_out_of_speed(self):
        xy = np.array([[0., 0.], [0., 800.], [0., 1600.]])
        obs = obs_for([[9, 6, 10], [3, 12, 1]], [[100, 460, 820], [5, 6, 7]])
        before = v4.arrival_features(obs, xy, [0., 0.], .5)
        np.testing.assert_allclose(before[0, 0, :2], [2.5, 25.])
        for arr in obs.values():
            arr[1] = np.nan
        obs["w10"][0, 0] = 500.
        after = v4.arrival_features(obs, xy, [0., 0.], .5)
        np.testing.assert_array_equal(before[0, 0, :2], after[0, 0, :2])

    def test_exact_v2_reconstruction_and_id(self):
        base = np.arange(24, dtype=np.float32).reshape(4, 6)
        tick = np.arange(40, dtype=np.float32).reshape(4, 10)
        tick[1, 0] = np.nan
        new = np.ones((4, 3), dtype=np.float32)
        old = np.column_stack([base[:, :-1], tick, base[:, -1]])
        sha = hashlib.sha256(old.tobytes()).hexdigest()
        matrix, restored = v4.stack_checked(base, tick, new, sha)
        self.assertEqual(restored, sha)
        np.testing.assert_array_equal(matrix[:, -1], base[:, -1])
        np.testing.assert_array_equal(matrix[:, -4:-1], new)
        with self.assertRaisesRegex(ValueError, "v2 input"):
            v4.stack_checked(base, tick[::-1], new, sha)
