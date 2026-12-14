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


def test_spread_by_lead_uses_only_mature_forecasts():
    t = np.arange(61)
    old = np.full((3, 61, 4), 500.)
    old[0] -= [1, 5, 10, 20]
    now = np.full((3, 2, 4), 500.)
    now[0] -= [2, 4, 10, 22]
    now[:, 1] = 50
    mask = d.spread_gate(t, old, now, 2050, 64)
    np.testing.assert_array_equal(mask, [[False, True, True, False], [False] * 4])
    old[:, -1] = 5000
    np.testing.assert_array_equal(mask, d.spread_gate(t, old, now, 2050, 64))


def test_gate_does_not_depend_on_other_evaluation_rows():
    old = np.full((3, 64, 4), 600.)
    current = np.full((3, 3, 4), 600.)
    gate = d.spread_gate(np.arange(64), old, current, 2050, 69)
    current[1, 2] += 42
    changed = d.spread_gate(np.arange(64), old, current, 2050, 69)
    np.testing.assert_array_equal(gate[:2], changed[:2])
    assert gate[2].all() and not changed[2].any()


def test_rolling_uses_past_only_and_unordered_rows():
    t = np.repeat(np.arange(0, 900, 3), 2)
    pred = np.full((len(t), 4), 400.)
    y = pred + 12.
    initial, control, last = d.rolling(t, pred, y, 2000.)
    assert (initial[t == 600] == 6.).all() and (initial[t < 336] == 0).all()
    assert (np.unique(t)[last >= 0] - last[last >= 0] >= 1).all()
    y[t > 595] = 1500.
    y2 = y.copy()
    y2[t > 595] = np.nan
    now = t <= 600
    reverse = np.where(now)[0][::-1]
    amended, simple, _ = d.rolling(t[reverse], pred[reverse], y2[reverse], 2000.)
    np.testing.assert_array_equal(initial[reverse], amended)
    np.testing.assert_array_equal(control[reverse], simple)


def test_rolling_no_trigger_for_old_data_or_direction_reversal():
    t = np.arange(0, 900, 3)
    p = np.full((len(t), 4), 400.)
    y = p + np.where(t[:, None] < 564, -20, 20)
    corrected, _, _ = d.rolling(t, p, y, 2000.)
    assert not corrected[-1].any()
    cutoff = t[-1] - 28 * 24
    y[t < cutoff] = 40000
    y[t >= cutoff] = 404
    out, _, _ = d.rolling(t, p, y, 2000.)
    assert (out[-1] == 2).all()


def test_daily_gate_only_uses_completed_days_and_counts_days():
    t = np.arange(24*18)
    raw = np.zeros((len(t), 4))
    y = np.full_like(raw, 10.)
    z = np.full_like(raw, 5.)
    mask = d.allow_recent(t, y, raw, z)
    assert not mask[t < 15*24].any() and mask[t >= 15*24].all()
    y[t >= 14*24] = -1000
    assert d.allow_recent(t, y, raw, z)[t == 15*24].all()
    assert not d.allow_recent(t, -abs(y), raw, z).any()
    assert not d.allow_recent(t, y, raw, raw).any()


def test_protected_replay_is_invariant_to_future_truth():
    t = np.arange(0, 24 * 61, 3)
    raw = np.full((len(t), 4), 500.)
    y = raw + 30.
    first = d.rolling(t, raw, y, 2050.)[0]
    mask = d.allow_recent(t, y, raw, first)
    assert mask[-1] and first[-1, 0] > 0
    # Change every target later than hour now - 1, including this issue.
    now = 24 * 47
    y[t + 5 > now] = -1.e5
    second = d.rolling(t, raw, y, 2050.)[0]
    after = d.allow_recent(t, y, raw, second)
    np.testing.assert_array_equal(mask[t <= now], after[t <= now])
    np.testing.assert_array_equal(first[t <= now], second[t <= now])
