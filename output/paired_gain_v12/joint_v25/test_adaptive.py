"""Synthetic maturity, drift, action and refitting regression tests."""
import unittest

import numpy as np

import adaptive as model


class TestAdaptive(unittest.TestCase):
    def setUp(self):
        t = np.array([0, 0, 0, 4, 5, 6, 341]) * model.HOUR
        y = np.repeat(np.array([1., 3., 70., 2., 1., 1., 1.])[:, None], 9, axis=1)
        self.data = dict(time=t, y=y, anchor=np.array([.94, .99, .9, .95, .97, .94, .97]))
        self.zero = np.zeros_like(y)

    def test_one_vote_maturity_and_discount(self):
        bias, count = model.drift(self.data, self.zero)
        np.testing.assert_array_equal(count[:4], 0.)
        self.assertAlmostEqual(count[4], 1., places=13)
        np.testing.assert_allclose(bias[4], 2/13)
        self.assertAlmostEqual(count[5], .5**(1/336))
        self.assertAlmostEqual(count[-1], sum(.5**((336-h)/336) for h in (0, 4, 5, 6)))
        pooled = model.drift(self.data, self.zero, pooled=True)[0]
        np.testing.assert_allclose(pooled[4], 74/3/13)
        np.testing.assert_array_equal(pooled[2], 0.)

    def test_future_perturbation(self):
        tail = self.data["y"].copy()
        tail[3:] += 77
        altered = dict(self.data, y=tail)
        for function in (lambda x: model.drift(x, self.zero)[0],
                         lambda x: model.trust(x, self.zero, self.zero+3)):
            before, after = function(self.data), function(altered)
            np.testing.assert_allclose(before[:-1], after[:-1], atol=1e-13, rtol=0.)
            self.assertGreater(np.max(abs(before[-1]-after[-1])), 1e-4)

    def test_trust_bounds_and_abstention(self):
        a = model.trust(self.data, self.zero, self.zero+3)
        np.testing.assert_array_equal(a[:4], [0., 0., 1., 0.])
        self.assertAlmostEqual(a[4], .5*6*1.1/(.02+9*1.1))
        neg = model.trust(self.data, self.zero, self.zero-1)
        np.testing.assert_array_equal(neg[self.data["anchor"]>=.94], 0.)
        self.assertEqual(model.trust(self.data, self.zero, self.zero+.1)[4], 1.)
        self.assertTrue((a <= model.trust(self.data, self.zero, self.zero+3, 0.)).all())

    def test_empty_high_group(self):
        data = dict(self.data, anchor=np.zeros(len(self.zero)))
        np.testing.assert_array_equal(model.trust(data, self.zero, self.zero+2), 1.)
        np.testing.assert_array_equal(model.drift(data, self.zero)[0], 0.)

    def test_rolling_origin_cutoff(self):
        rng = np.random.default_rng(17)
        def dataset(hours):
            n = len(hours)
            data = {k:rng.random((n, 9)) for k in ("v17", "common", "product", "y")}
            data.update(time=hours*model.HOUR, anchor=rng.random(n), state=rng.integers(0,3,n),
                        weather=rng.random((n,4,3)), spread=rng.random((n,4)),
                        forecast=rng.random((n,4)))
            return data
        train, test = dataset(np.arange(-400, -4)), dataset(np.arange(710))
        first, fits = model.rolling_target(train, test)
        np.testing.assert_array_equal(fits[:,1], [396, 396+332, 396+668])
        test["y"][332:] += .2
        second, _ = model.rolling_target(train, test)
        np.testing.assert_array_equal(first[:672], second[:672])
        self.assertGreater(np.max(abs(first[672:] - second[672:])), 1e-4)

    def test_direct_history(self):
        rng = np.random.default_rng(42)
        hours = np.unique(rng.integers(0, 4500, 130))
        votes = rng.normal(size=(len(hours),4))
        for power in (1, 2):
            age = hours[:,None] - hours - 5
            exact = np.where(age>=0, .5**(power*age/336), 0.) @ votes
            actual = model.history(hours*model.HOUR, votes, power)
            np.testing.assert_allclose(actual, exact, atol=1e-12, rtol=0.)


if __name__ == "__main__":
    unittest.main()
