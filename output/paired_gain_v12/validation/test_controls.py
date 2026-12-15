"""Causality, maturity, nearest actions and prefix checks for the V15 controls."""
import unittest
import numpy as np

import run
import controls


class ControlsTest(unittest.TestCase):
    def test_five_hours_and_one_vote_per_origin(self):
        rows = [np.arange(2), np.array([2]), np.array([3]), np.array([4])]
        times = np.array([0, 4, 5, 11])
        x = np.ones((5, 4, 1))
        y = np.ones((5, 4))
        y[2:] = 2
        arr = controls.linear_controls(x, y, y * 0, np.zeros((5, 4, 10)), rows, times)
        np.testing.assert_array_equal(arr[:3], 0.)
        np.testing.assert_allclose(arr[3, :, 0], 1 / 17)
        np.testing.assert_allclose(arr[3, :, 2], .1 / 17)
        weights = np.exp2((times[:3] + 5 - 11) / 672)
        np.testing.assert_allclose(arr[4, :, 0], (weights @ [1, 2, 2]) / (16 + sum(weights)))

    def test_feedback_prefix(self):
        rows = [np.array([j]) for j in range(31)]
        hours = 3 * np.arange(len(rows))
        rng = np.random.default_rng(88)
        x = rng.normal(size=(31, 4, 7))
        y = rng.normal(size=(31, 4))
        z = rng.normal(size=(31, 4, 10))
        first = controls.linear_controls(x, y, y * 0, z, rows, hours)
        y[19:] *= -1
        z[19:] *= -1
        second = controls.linear_controls(x, y, y * 0, z, rows, hours)
        np.testing.assert_array_equal(first[:21], second[:21])

    def test_nearest_and_refinement(self):
        np.testing.assert_array_equal(controls.project(np.array([0., -2.5, 15., -75.]), 2000),
                                      [0., 0., 10., -80.])
        choices = np.array([0., -10., 20., 80.])
        scores = -(controls.original.ACTIONS * 2000 - np.array([[1.], [-12.], [23.], [85.]]))**2
        np.testing.assert_allclose(controls.refine(scores, choices, 2000), [0., -12., 23., 80.])

    def test_selection_ignores_immature_origins(self):
        ref = dict(issue=np.array([0, 1]) * controls.HOUR, truth=np.zeros((2, 4)))
        p = {k: np.ones((2, 5, 4)) for k in controls.POOL}
        p["tree"][0] = 0
        p["tree"][1] = 100
        p["v15"] = p["direct"] = np.zeros_like(p["tree"])
        selection = run.choose(ref, p, 5 * controls.HOUR)
        self.assertEqual(selection["model"], "tree")
        self.assertEqual(selection["eligible"], 1)


if __name__ == "__main__":
    unittest.main()
