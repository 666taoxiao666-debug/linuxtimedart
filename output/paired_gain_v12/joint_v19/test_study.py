import unittest
import numpy as np
from study import laws, paths, fit, static, cost
from scipy.optimize import minimize


class Tests(unittest.TestCase):
    def test_causal(self):
        rng = np.random.default_rng(11)
        times = np.repeat(np.arange(95), 2) * paths.HOUR
        units = np.tile(np.arange(2), 95)
        ids = np.arange(len(times))
        measured = rng.normal(size=(len(times), 4))
        raw = rng.normal(size=(len(times), 48, 4))
        keep, sim, c = laws.mature_templates(times, units, ids, measured, raw)
        assert not keep[103] and keep[104]
        assert (units[sim] == units[keep, None]).all()
        measured[112:] += 100
        raw[122:] *= -3
        k2, s2, c2 = laws.mature_templates(times, units, ids, measured, raw)
        np.testing.assert_array_equal(k2, keep)
        np.testing.assert_array_equal(sim[:18], s2[:18])
        np.testing.assert_array_equal(c[:18], c2[:18])

    def test_margin(self):
        rng = np.random.default_rng(12)
        raw = rng.normal(size=(8, 48, 4))
        for a in (.5, 1., 2.):
            values = paths.reorder(raw, laws.deform(raw, a))
            np.testing.assert_array_equal(np.sort(values, axis=1), np.sort(raw, axis=1))
            if a == 1.:
                np.testing.assert_array_equal(values, raw)

    def test_fit(self):
        rng = np.random.default_rng(15)
        data = {k: rng.uniform(size=(100, 9)) for k in ("v17", "tight", "wide", "y")}
        result = fit(np.arange(100), data, laws.SHAPE)
        def objective(w):
            score = cost(data["y"], static(data, laws.SHAPE, w))
            return score[:, 0].sum() + .1 * (score[:, 1:].sum()/3 + w@w)
        reference = minimize(objective, np.zeros(2), bounds=[(0, 1)]*2,
                             constraints={"type":"ineq", "fun":lambda w: 1-w.sum()}, tol=1e-12)
        np.testing.assert_allclose(reference.x, result, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
