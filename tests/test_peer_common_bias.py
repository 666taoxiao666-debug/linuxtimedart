import numpy as np
import pytest

from scripts import diagnose_peer_common_bias as d


def test_issue_maturity_and_sparse_bins():
    t = np.arange(101)
    x = np.full((101, 4), 200.)
    y = x + 60.
    y[-1] = -1.e6
    table = d.history(t, x, y, 104, 2000)
    assert table["rows"] == 100 and table["latest_target"] == 103
    assert table["shifts"] == [0., 20., 0., 0., 0.]
    y[-1] = 1.e6
    assert table == d.history(t, x, y, 104, 2000)


def test_reversal_and_repeated_turbines_do_not_trigger():
    t = np.arange(100)
    x = np.ones((100, 4)) * 500
    y = x + np.where(t[:, None] < 50, 20, -20)
    assert not any(d.history(t, x, y, 105, 2000)["shifts"])
    t = np.repeat(np.arange(10), 10)
    assert not any(d.history(t, x, x + 10, 105, 2000)["shifts"])


def test_correction_uses_forecast_only():
    x = np.array([[0., 100., 500., 1500., 1900.]])
    z = d.correction(x, 2000., dict(shifts=[-1., 2., 3., 4., 5.]))
    np.testing.assert_array_equal(z, [[-1., 2., 3., 4., 5.]])
    with pytest.raises(ValueError):
        d.correction(x, 2000., dict(shifts=[0., 0., 0., 30., 0.]))


def test_shared_is_posthoc_and_ties_do_not_count():
    x = np.ones((6, 3, 2, 4))
    x[0, 0, 0] = -1.
    x[3, 1, 0] = 0.
    x[:, :, 1] = -2.
    truth = np.zeros((2, 4))
    w = d.shared_weight(x, truth)
    np.testing.assert_allclose(w[:, 0], [1/3, 1.])
    rng = np.random.default_rng(3)
    change = rng.normal(size=(2, 4))
    direct = change[None] * ((x.min(0) > truth) | (x.max(0) < truth))
    np.testing.assert_allclose((change*w).mean(), direct.mean())


def test_lag_uses_clock_and_no_lookahead():
    t = np.repeat([0, 3, 6, 15], 3)
    p = np.zeros((12, 4))
    y = p.copy() + 1
    y[t == 3] = -1
    result = d.recent(t, y, p)
    assert result["coverage"] == .25
    assert result["agreement"] == [1.] * 4


def test_pairs_keep_turbines_together():
    t = np.repeat(np.arange(30), 3)
    delta = np.full((len(t), 4), 2.)
    assert d.paired(delta, t, np.ones_like(delta)) == dict(gain=2., ci=[2., 2.])


@pytest.mark.parametrize("tag", ["test", "2024", "sealed"])
def test_scope(tag):
    with pytest.raises(ValueError):
        d.load(None, "HoT", tag, 10)
