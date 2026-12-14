import numpy as np
from scripts import paired_gain_v6 as method


def test_curve_and_operating_states():
    last = np.zeros((80, 21))
    last[:, 0] = np.repeat([1., 2., 3., 4.], 20)
    last[:, 5] = 15
    last[:, 20] = np.repeat([-3., 900., 800., 2000.], 20)
    original = last.copy()
    ref = method.reference(last)
    np.testing.assert_array_equal(last, original)
    assert ref["power"] == [-3., 900., 900., 2000.]
    last[:3, 0] = 4.25
    last[:3, 20] = [2000, 1900, 1000]
    last[1, 4] = 30
    obs = method.conditions(last, ref, 2000)
    np.testing.assert_array_equal(obs["state"][:3], [0, 1, 2])
    assert obs["up"][0] == 50
    assert obs["down"][0] == 1100


def test_projection_constants_and_no_future_rows():
    x = np.column_stack([np.arange(20), np.ones(20)])
    y = np.column_stack([np.arange(20), np.arange(20)[::-1]]) / 20
    forecast, params = method.project(x, y)
    np.testing.assert_allclose(forecast.mean(axis=0), y.mean(axis=0))
    single, _ = method.project(x[:1], None, params)
    np.testing.assert_allclose(single, forecast[:1])
    assert abs(forecast - y).max() < .002


def test_frozen_batch_and_zero_signal():
    rng = np.random.default_rng(28)
    n = 60
    shape = (n, 5, 4)
    batch = dict(issue=np.arange(n), last=rng.normal(size=(n, 21)), prev=rng.normal(size=(n, 21)),
                 LUG=rng.uniform(0, 2000, shape), direct=rng.uniform(0, 2000, shape),
                 state=rng.integers(3, size=n), sector=rng.integers(3, size=n),
                 up=rng.uniform(50, 900, n), down=rng.uniform(50, 900, n))
    batch["probs"] = {k: rng.dirichlet([1, 1, 1], shape) for k in ("L", "LG", "LU", "LUG", "raw")}
    params = method.fit(batch, 2000, rng.uniform(0, 2000, (n, 4)))
    pred, _ = method.predict(batch, 2000, params)
    one = {k: v[:1] for k, v in batch.items() if k != "probs"}
    one["probs"] = {k: v[:1] for k, v in batch["probs"].items()}
    single, _ = method.predict(one, 2000, params)
    for arm in pred:
        np.testing.assert_allclose(single[arm], pred[arm][:1], rtol=0, atol=1e-8)
    zero = np.zeros(shape)
    slopes = method.shrink(batch["issue"], zero.astype(int), zero, batch["direct"], "response")
    np.testing.assert_array_equal(slopes, np.zeros(36))
