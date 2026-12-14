import numpy as np
from scripts import paired_gain_v8 as v8
from scripts import paired_gain_v7 as v7


def inputs():
    random = np.random.default_rng(2024)
    issue = np.repeat(np.arange(60), 2) * v8.data.HOUR
    cells = random.integers(0, 3240, (len(issue), 5, 4))
    error = random.choice([-100., -16., 0., 4., 120.], size=cells.shape)
    return issue, cells, error


def test_distribution_reproduces_every_action_including_ties():
    issue, cells, error = inputs()
    table = v7.estimate(issue, cells, error, 2050)
    side, tail = v8.distribution(table, 2050)
    profit, _, _ = v8.surface(side, tail, np.ones((16, 2)), 2050)
    exact = table[..., 0] - table[..., 1] - table[..., 2]
    np.testing.assert_allclose(profit, exact, atol=1e-10)
    assert (side.sum(-1) < .9999).any()
    assert np.all(np.diff(tail, axis=-2) <= 1e-10)


def test_time_order_and_same_origin_repetition():
    issue, cells, error = inputs()
    for fit, hold in v8.forward_folds(issue):
        assert issue[fit].max() + 5 * v8.data.HOUR <= issue[hold].min()
        assert not np.any(fit & hold)
    table = v7.estimate(issue, cells, error, 2300)[0]
    a = v8.calibrate(issue, cells, error, table, 2300)
    b = v8.calibrate(issue.repeat(2), cells.repeat(2, 0), error.repeat(2, 0), table, 2300)
    np.testing.assert_allclose(a, b)


def test_zero_direction_edge_abstains_and_preserves_mass():
    issue, cells, error = inputs()
    table = v7.estimate(issue, cells, error, 2050)
    side, tail = v8.distribution(table, 2050)
    value, mass, calibrated = v8.surface(side, tail, np.tile([0., 2.], (16, 1)), 2050)
    np.testing.assert_allclose(mass.sum(-1), side.sum(-1))
    assert np.all(value <= 1e-10)
    assert np.all(calibrated <= tail + 1e-10)
    old = dict(table_response=table, selective=v7.choose(table, 2050, "selective")[0],
               forced=v7.choose(table, 2050, "forced")[0])
    fitted = dict(calibration=np.tile([0., 2., 0.], (4, 16, 1)))
    v8.actions(old, fitted, 2050)
    assert (fitted["calibrated"] == 0).all()
    assert (fitted["forced"] != 0).all()
