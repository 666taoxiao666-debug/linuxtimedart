import numpy as np
from scripts import paired_gain_v5 as method


def test_wind_labels_with_missing_window_and_thresholds():
    hour = method.data.HOUR
    rows = np.zeros((28, 21))
    rows[23:28, 0] = [5, 4, 6, 3, 7]
    issue = np.array([23, 27]) * hour
    sample = dict(turbines=np.zeros(2), issue=issue, times=issue[:, None] + np.arange(1, 5) * hour,
                  idx=np.stack((np.arange(24), np.arange(4, 28))), truth=np.zeros((2, 4)))
    np.testing.assert_array_equal(method.wind_labels(sample, rows), [[1, 2, 0, 2], [3] * 4])
    sample["truth"][0, 0] = 11
    with np.testing.assert_raises(AssertionError):
        method.wind_labels(sample, rows)


def test_features_at_issue_and_mask():
    table = dict(masks=np.ones((1, 13)), current=np.ones((1, 13)) * 6, hist=np.array([5]), age=np.array([9]))
    table["masks"][0, 7] = 0
    farm = dict(rows=np.ones((24, 21)), tables=[table], vix={f"d{d}": 0 for d in method.v2.DELAYS})
    sample = dict(idx=np.arange(24)[None, :], hidx=np.zeros((1, 24), int))
    x = method.features(farm, sample, "LUG")
    assert np.isnan(x[1, -2:]).all()
    assert x[0, -1] == 1
    sample["truth"] = np.full((1, 4), 900)
    table["current"][0, 7] = 99
    np.testing.assert_array_equal(method.features(farm, sample, "LUG", np.array([2])), x[8:12])


def test_zero_drift_per_condition_and_frozen_inference():
    rng = np.random.default_rng(2024)
    raw = {k: rng.dirichlet([1, 1, 1], (80, 5, 4)) for k in method.SOURCES}
    labels = rng.integers(0, 4, (80, 4))
    temp = method.temperatures(raw, labels)
    anchor = rng.uniform(0, 2000, 80)
    base = rng.uniform(0, 2000, (80, 5, 4))
    train = dict(issue=np.arange(80), truth=rng.uniform(0, 2000, (80, 4)))
    params = method.correction(raw, temp, base, anchor, 2000, training=train)
    pred, probs = method.correction(raw, temp, base, anchor, 2000, fitted=params)
    cell = method.context(base, anchor, 2000)
    z, _ = method.signal(raw, probs, "balanced", cell)
    np.testing.assert_allclose(np.bincount(cell.ravel(), z.ravel()), 0, atol=1e-12)
    one = {k: v[:1] for k, v in raw.items()}
    first, _ = method.correction(one, temp, base[:1], anchor[:1], 2000, fitted=params)
    np.testing.assert_array_equal(first["balanced"], pred["balanced"][:1])
    flat = np.zeros_like(base)
    np.testing.assert_array_equal(method.slopes(train["issue"], cell // 2, flat, base), np.zeros(12))
