import numpy as np
from scripts import paired_gain_v7 as method


def test_exact_cost_including_zero_and_overshoot():
    residual = np.array([-12., -4., 0., 3., 5., 8., 12.])
    for a in (10., -10.):
        right, wrong, excess, gain = method.components(residual, a)
        actual = abs(residual) - abs(residual - a)
        np.testing.assert_array_equal(actual, right - wrong - excess)
        np.testing.assert_array_equal(gain, np.maximum(actual, 0))
        assert wrong[2] == 10


def test_abstention_and_matched_forcing():
    table = np.zeros((6, 3, 10, 4))
    table[0, 0, 1, 0] = 5
    table[:, 1, 2, 0] = 4
    table[:, 1, 3, 0] = 4
    table[:, 2, 1, 0] = 3
    table[2, 2, 1, 1] = 5
    selective, _, _ = method.choose(table, 2000, "selective")
    forced, _, _ = method.choose(table, 2000, "forced")
    mean, _, _ = method.choose(table, 2000, "mean")
    np.testing.assert_array_equal(selective, [0, 10, 0])
    np.testing.assert_array_equal(mean, [-5, 10, -5])
    assert (forced != 0).all()
    assert forced[1] == selective[1]


def test_origin_counts_and_purged_block():
    origins = np.repeat(np.arange(10), 2)
    codes = np.zeros((20, 5, 4), int)
    residual = np.ones(codes.shape) * 100
    residual[:4] = -100
    a = method.estimate(origins, codes, residual, 2000)
    residual[:4] = 100
    b = method.estimate(origins, codes, residual, 2000)
    np.testing.assert_allclose(a[1], b[1])
    assert not np.allclose(a[0], b[0])
    np.testing.assert_allclose(b[0, 0, :, :2].sum(axis=-1), abs(method.ACTIONS) * 2000)
    repeated = method.estimate(origins.repeat(2), codes.repeat(2, 0), residual.repeat(2, 0), 2000)
    np.testing.assert_allclose(repeated, b)
