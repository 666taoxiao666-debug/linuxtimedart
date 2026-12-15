import numpy as np

from scripts import paired_gain_v11 as model


def test_same_machine_witness_including_endpoints():
    issue = np.array([0, 4, 0, 7, 0, 8, 0, 3]) * model.v9.HOUR
    unit = np.repeat(np.arange(4), 2)
    np.testing.assert_array_equal(model.matched(issue, unit), [1, 0, 1, 0, 0, 0, 0, 0])


def test_delayed_votes_group_weight_and_elapsed_time():
    issue = np.array([0, 11, 12, 0, 684]) * model.v9.HOUR
    group = np.tile([0, 1], (5, 1))
    valid = np.zeros_like(group, bool)
    valid[issue == 0] = True
    valid[3, 1] = False
    history = model.History(issue, group, valid)
    votes = np.zeros((5, 2, 1))
    votes[0, :, 0] = [1., 4.]
    votes[3, :, 0] = [3., 1.]
    np.testing.assert_allclose(history.total(votes)[..., 0], [[0, 0], [0, 0], [2, 4], [0, 0], [1, 2]])


def test_conditional_payoff_includes_downside_and_centers_weather():
    issue = np.array([0, 12]) * model.v9.HOUR
    history = model.History(issue, np.zeros((2, 2), int), np.ones((2, 2), bool))
    labels = np.array([[0, 2], [3, 3]])
    p = np.broadcast_to([.5, 0., .5], (2, 2, 3)).copy()
    p[1, 0] = [0., 0., 1.]
    gain = np.broadcast_to(np.array([-1., 1.])[None, :, None], (2, 2, 5))
    base = np.zeros_like(gain)
    common, _, mixed, _, upside, _ = model.scenarios(history, labels, p, gain, base, base)
    np.testing.assert_allclose(common, 0.)
    np.testing.assert_allclose(mixed[1, 1], 0.)
    np.testing.assert_allclose(mixed[1, 0], .5 / 24.5)
    np.testing.assert_allclose(upside[1, 0], mixed[1, 0] / 2)


def test_confidence_uses_mature_forecasts_only():
    issue = np.array([0, 11, 12]) * model.v9.HOUR
    group = np.zeros((3, 1), int)
    history = model.History(issue, group, group == 0)
    contrast = np.ones((3, 1, 2, 5))
    outcome = contrast.copy()
    outcome[:, :, 0] = -1.
    actual = model.confidence(history, contrast, outcome)
    np.testing.assert_allclose(actual[:, 0], [[0., 0.], [0., 0.], [0., .2]])


def test_replay_prefix_unknown_labels_and_delay_isolation():
    rng = np.random.default_rng(2024)
    n = 90
    times = np.arange(n) * model.v9.HOUR
    truth = 500 + rng.normal(size=(n, 4)) * 100
    p = rng.dirichlet([2, 1, 2], (n, 5, 4))
    label = rng.integers(0, 4, size=(n, 4))
    policy = (np.full((1, 5), .499), np.zeros((1, 5)), np.ones(1))

    def run(length):
        ref = dict(issue=times[:length], turbines=np.zeros(length), truth=truth[:length])
        cell = np.zeros((length, 5, 4), int)
        return model.replay(ref, cell + 500., cell, p[:length], label[:length], policy,
                            np.zeros((*cell.shape, 5)), cell, 2050)

    values, details = run(n)
    early, short = run(70)
    for key in values:
        np.testing.assert_array_equal(values[key][:70], early[key])
    for key in ("alpha", "utility", "mixed", "common"):
        np.testing.assert_allclose(details[key][:70], short[key])
    truth[59:] += 1000
    label[59:] = 0
    p[:, 2] = [1, 0, 0]
    changed, after = run(n)
    for key in values:
        np.testing.assert_array_equal(values[key][:71, :2], changed[key][:71, :2])
    np.testing.assert_allclose(details["utility"][:71, 3:], after["utility"][:71, 3:])
    assert np.any(details["common"][71:] != after["common"][71:])
    assert np.any(details["mixed"][:, 2] != after["mixed"][:, 2])
    assert np.any(values["dynamic"] == 500)
    assert np.all(values["forced"] != 500)
