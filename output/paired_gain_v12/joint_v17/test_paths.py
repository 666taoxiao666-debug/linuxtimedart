"""Synthetic regressions for availability, margins and constrained decisions."""
import unittest
import numpy as np

import paths


class TestPaths(unittest.TestCase):
    def test_maturity_and_no_future(self):
        rng = np.random.default_rng(54)
        times = np.arange(80) * paths.HOUR
        unit = np.zeros(80, dtype=int)
        x = rng.normal(size=(80, 3))
        target = rng.normal(size=(80, 4))
        center = np.zeros_like(target)
        choices = dict.fromkeys(paths.MODELS, 1)
        pred = paths.evaluate(times, unit, x, target, center, choices)
        self.assertEqual(pred["idx"][51, 0], -1)
        self.assertEqual(max(pred["idx"][52]), 47)
        target[56:] = 1.e5
        x[61:] *= -9
        shifted = paths.evaluate(times, unit, x, target, center, choices)
        for key in (*paths.MODELS, "discrete", "projected"):
            np.testing.assert_array_equal(pred[key][:9], shifted[key][:9])

    def test_equal_margins(self):
        paths_ = np.tile(np.linspace(-.04, .04, 48)[None, :, None], (1, 1, 4))
        template = paths_.copy()
        template[:, :, 1] *= -1
        changed = paths.reorder(paths_, template)
        np.testing.assert_array_equal(np.sort(changed, axis=1), paths_)
        original, roots = paths.summarize(paths_)
        independent, other = paths.summarize(paths_, True)
        self.assertTrue(np.all(roots == 0) and np.all(other > 0))
        np.testing.assert_allclose(original[:, :4], independent[:, :4])
        np.testing.assert_allclose(paths.crps(paths_, np.zeros((1, 4))),
                                   paths.crps(changed, np.zeros((1, 4))))

    def test_graph(self):
        rng = np.random.default_rng(77)
        sample = rng.normal(0, .05, (10, 48, 4))
        stats = paths.summarize(sample)[0]
        c = np.zeros((10, 4))
        linear, mat = paths.graph(stats, 20, 0.)
        answer = paths.soft(stats[:, :4, 0]) / (20 + stats[:, :4, 1])
        np.testing.assert_allclose(paths.continuous(linear, mat, c), answer.clip(-.04, .04))
        linear, mat = paths.graph(stats, 20, 2.)
        action = paths.continuous(linear, mat, c)
        projected, grid = paths.discrete(linear, mat, c, action)
        def loss(x):
            return (.5 * x * (x @ mat[0]) - x * linear[0] + .04 * abs(x)).sum()
        self.assertLessEqual(loss(action[0]), loss(grid[0]) + 1e-12)
        self.assertLessEqual(loss(grid[0]), loss(projected[0]) + 1e-12)

    def test_box_and_abstention(self):
        center = np.array([[.04, -.04, 0., 0.]])
        score = np.array([[1., -1., .04, -.02]])
        step = paths.continuous(score, np.eye(4)[None] * 20, center)
        np.testing.assert_array_equal(step, np.zeros_like(center))

    def test_cold_and_duplicate(self):
        times = np.arange(10) * paths.HOUR
        x = np.ones((10, 4))
        result = paths.evaluate(times, times, x, x, x * 0., None)
        self.assertTrue((result["idx"] == -1).all())
        with self.assertRaises(ValueError):
            paths.neighbors(times * 0, times * 0, x)


if __name__ == "__main__":
    unittest.main()
