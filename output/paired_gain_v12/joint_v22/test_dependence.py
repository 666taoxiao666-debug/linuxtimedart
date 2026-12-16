import unittest

import numpy as np
from scipy.optimize import minimize

import dependence as model
import replay


class DependenceTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_delay_and_future_perturbation(self):
        n = 240
        data = {k:self.rng.random((n, 9)) for k in ("y", "v17", "product", "common", "context")}
        data["anchor"] = self.rng.random(n)
        data["time"] = np.repeat(np.arange(n//2), 2) * replay.HOUR
        train = {k:v.copy() for k,v in data.items()}
        before = model.calibrate(train, data)[0]
        data["y"][100:] += 5
        data["anchor"][110:] = 0
        after = model.calibrate(train, data)[0]
        np.testing.assert_allclose(before[:110], after[:110], atol=1e-12, rtol=0)
        np.testing.assert_allclose(model.membership(data, "joint").sum(axis=1), 1.)

    def test_joint_projection(self):
        data = {k:self.rng.random((12, 9)) for k in ("v17", "product", "common", "y")}
        prior = np.full((12, 2), .15)
        w = model.projection(data, data["y"], prior)
        for i, row in enumerate(w):
            x = np.stack([data[k][i]-data["v17"][i] for k in ("product","common")])
            def objective(q):
                err = data["v17"][i] + q @ x - data["y"][i]
                return (err**2 @ model.study.LOSS) + .003*np.sum((q-prior[i])**2)
            ref = minimize(objective, prior[i], method="SLSQP", bounds=[(0,1)]*2,
                           constraints={"type":"ineq", "fun":lambda q:1-q.sum()}, tol=1e-13)
            self.assertLess(abs(objective(row)-ref.fun), 1e-9)

    def test_suffix_permutation(self):
        raw = self.rng.integers(-3, 14, size=(5, 48, 4)).astype(float)
        actual = model.seams(raw, 10)
        for j in range(6):
            cut = 1+j//2
            for i, sample in enumerate(raw):
                prefix = sample[sample[:,cut-1].argsort(kind="stable"),:cut]
                rank = sample[:,cut].argsort(kind="stable")
                suffix = sample[rank[::-1] if j%2 else rank,cut:]
                other = np.column_stack([prefix,suffix])
                np.testing.assert_array_equal(np.sort(other,axis=0), np.sort(sample,axis=0))
                np.testing.assert_allclose(actual[i,j], model.verify.summary(other,10))

    def test_abstain(self):
        base = self.rng.random((8, 9))
        output, choice, weight = model.transport(base, base, self.rng.random((8, 6, 9)))
        np.testing.assert_array_equal(output, base)
        self.assertTrue((choice == -1).all() and (weight == 0).all())


if __name__ == "__main__":
    unittest.main()
