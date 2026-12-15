import numpy as np
from scripts import paired_gain_v10 as model


def test_charge_identification_and_bounds():
    g = np.array([0., .02, .03, .1, .1])
    c = np.array([0., .04, .1, .06, .05])
    expected = np.array([0., .03, .01, -.02, -.5])
    np.testing.assert_allclose(model.price(g, c, expected), [.5, 0., .2, 2., 2.])


def test_maturity_volume_spacing_and_delay_isolation():
    times = np.array([5, 0, 0, 4, 677]) * model.v9.HOUR
    x = np.ones((5, 2, 1, 1))
    y = np.zeros(x.shape[:-1])
    y[1, 0] = 1.
    y[2, 0] = -1.
    weight = np.zeros_like(y)
    weight[1:3] = 1.
    weight[1] = 3.
    output = model.fit_online(times, x, y, weight)
    np.testing.assert_allclose(output[:, 0, 0], [.5 / 33, 0, 0, 0, .25 / 32.5])
    np.testing.assert_array_equal(output[:, 1], 0)
    np.testing.assert_array_equal(model.fit_online(times, x, y, weight, lag=678), 0.)


def test_matches_explicit_weighted_ridge():
    rng = np.random.default_rng(41)
    hours = rng.permutation(np.repeat([0, 1, 8, 11, 13, 500, 802], 3))
    x = rng.normal(size=(len(hours), 2, 4, 3))
    w = rng.integers(0, 5, size=x.shape[:-1]).astype(float)
    y = rng.normal(size=w.shape)
    actual = model.fit_online(hours * model.v9.HOUR, x, y, w)
    for t in np.unique(hours):
        for delay in range(2):
            weight = np.zeros_like(w[:, 0])
            for old in np.unique(hours[hours <= t - 5]):
                mask = hours == old
                size = w[mask, delay]
                weight[mask] = size / max(size.sum(), 1) * 2 ** ((old + 5 - t) / 672)
            design = x[:, delay].reshape(-1, 3)
            gram = design.T @ (design * weight.reshape(-1, 1))
            beta = np.linalg.solve(gram + 32 * np.eye(3), design.T @ (weight * y[:, delay]).ravel())
            np.testing.assert_allclose(actual[hours == t, delay], x[hours == t, delay] @ beta, atol=1e-13)


def test_frozen_prefix_and_unavailable_labels():
    hours = np.tile(np.arange(18), 2)
    shape = (len(hours), 5, 4)
    q = np.array([[.525, .51, .49, .48, .47]])
    policy = (q, np.array([[.2, .4, .8, 1.6, 3.2]]), np.ones(1))
    base = np.full(shape, 75.)

    def run(y, keep):
        rows = base[keep]
        return model.replay(hours[keep] * model.v9.HOUR, y[keep], rows, np.zeros_like(rows, int),
                            np.zeros_like(rows), np.full_like(rows, .6), policy,
                            np.zeros((*rows.shape, 5)), 2050)

    # Midpoint of the two endpoint forecasts avoids saturating the penalty before perturbation.
    truth = np.full((len(hours), 4), 80.125)
    full = run(truth, slice(None))
    keep = hours <= 12
    prefix = run(truth, keep)
    changed = truth.copy()
    changed[hours > 7] = 30.
    perturbed = run(changed, slice(None))
    for a, b, c in zip(full[1:], prefix[1:], perturbed[1:]):
        np.testing.assert_allclose(a[keep], b)
        np.testing.assert_allclose(a[keep], c[keep])
    for k, arr in full[0].items():
        np.testing.assert_array_equal(arr[keep], prefix[0][k])
        np.testing.assert_array_equal(arr[keep], perturbed[0][k][keep])
    assert np.any(full[1] != perturbed[1])
    assert np.any(full[2] != perturbed[2])
    np.testing.assert_array_equal(full[0]["dynamic"][hours < 5], full[0]["half"][hours < 5])


def test_same_farm_fixed_gate():
    records = {i: {"V2": {"gains": {k: {"days7": [1, 3]} for k in (*model.JOINT, *model.CONTROLS)}}}
               for i in range(3)}
    records[0]["V2"]["gains"]["free"]["days7"] = [-1, 2]
    records[1]["V2"]["gains"]["half"]["days7"] = [0, 2]
    tests = model.decisions(records, False)
    assert tests["free"]["passed"] and tests["half"]["passed"]
    assert tests["fixed"] == dict(farms=[2], passed=False)
    assert not tests["replace"]["passed"]
