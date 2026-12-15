import numpy as np

from scripts import paired_gain_v9 as model


def test_coverage_utility_equals_exact_mae_gain():
    errors = np.array([-250., 0., 1., 4., 6., 16., 46., 80., 200.])
    grid = model.GRID * 2050
    step = np.diff(grid, prepend=0)
    gain = np.cumsum(step * (2 * model.coverage(errors, 2050) - 1), axis=1)
    np.testing.assert_allclose(gain, abs(errors[:, None]) - abs(errors[:, None] - grid), atol=1e-12)


def test_signed_prior_recovers_both_sides():
    actions = np.repeat(model.GRID * 2050, 2) * np.tile([1, -1], 5)
    correct = np.where(actions > 0, .58, .42) * abs(actions)
    table = np.zeros((6, 2, 10, 4))
    table[..., 0] = correct
    table[..., 1] = abs(actions) - correct
    table[1, :, :, 2] = 1
    full = table[0, ..., 0] - table[0, ..., 1]
    q, charge, direction = model.prior(table, full, np.array([5., -5.]), 2050)
    np.testing.assert_allclose(q, np.repeat([[.58], [.42]], 5, axis=1))
    np.testing.assert_allclose(charge, 1)
    np.testing.assert_array_equal(direction, [1, -1])


def test_uneven_spacing_equal_origin_vote_and_maturity():
    hours = np.array([5, 0, 0, 4, 77, 0]) * model.HOUR
    group = np.zeros((6, 1, 1), dtype=int)
    innovation = np.zeros((6, 1, 1, 5))
    innovation[hours == 0] = 1
    fast, slow = model.history(hours, group, innovation)
    np.testing.assert_allclose(fast[0], 1 / 33)
    np.testing.assert_allclose(slow[0], 1 / 129)
    np.testing.assert_allclose(fast[hours < 5 * model.HOUR], 0.)
    np.testing.assert_allclose(fast[4], .5 / (32 + .5 + 2 ** (-68 / 72) + 2 ** (-67 / 72)))
    np.testing.assert_allclose(model.history(hours, group, innovation, extra=168), 0.)


def test_disagreement_gate_and_action_sign():
    np.testing.assert_allclose(model.agreement(np.array([.1, -.2, -.1]), np.array([.2, .2, -.05])),
                               [.1, 0., -.05])
    q = np.array([[.53, .51, .49, .47, .44]] * 3)
    change = np.array([[.02], [0.], [-.04]])
    direction = np.array([-1, 1, 1])
    action, proposal = model.choose(q, change, 0., direction, 2000)
    np.testing.assert_allclose(action, [-20., 10., 0.])
    np.testing.assert_allclose(proposal, [-20., 10., 5.])


def test_weather_and_delay_isolation():
    shape = (1, 5, 4)
    weather = np.broadcast_to([-.25, .25, 0., .25], shape)
    state = np.zeros(shape, int)
    direction = np.ones(shape)
    for name, count in [("dynamic", 20), ("no_weather", 10), ("no_state", 20)]:
        assert len(np.unique(model.contexts(direction, state, weather, name))) == count


def test_prefix_invariance_immature_feedback_and_cross_delay():
    hours = np.tile(np.arange(24), 2)
    shape = (len(hours), 5, 4)
    error = np.full(shape, 30.)
    q = np.array([[.501, .49, .485, .48, .45]])
    policy = (q, np.zeros_like(q), np.ones(1))

    def run(residual, index):
        rows = residual[index]
        return model.replay(hours[index] * model.HOUR, rows, np.zeros_like(rows, int),
                            np.zeros_like(rows), policy, 2050)

    before = hours <= 12
    actions, delta = run(error, slice(None))
    small, prefix = run(error, before)
    np.testing.assert_array_equal(delta[before], prefix)
    changed = error.copy()
    changed[hours > 7, 0] = -1000
    other, drift = run(changed, slice(None))
    np.testing.assert_array_equal(delta[before], drift[before])
    np.testing.assert_array_equal(delta[:, 1:], drift[:, 1:])
    assert np.any(delta != drift)
    for name in actions:
        np.testing.assert_array_equal(actions[name][before], small[name])
        np.testing.assert_array_equal(actions[name][before], other[name][before])
        np.testing.assert_array_equal(actions[name][:, 1:], other[name][:, 1:])


def test_gate_requires_same_farms():
    arms = ("LUG", *model.JOINT, *model.CONTROLS)
    scores = {i: {"V2": {"gains": {k: {"days7": [1, 2]} for k in arms}}} for i in range(3)}
    scores[0]["V2"]["gains"]["direct"]["days7"] = [0, 1]
    scores[1]["V2"]["gains"]["static"]["days7"] = [-1, 1]
    outcome = model.decisions(scores, False)
    assert outcome["direct"]["passed"] and outcome["static"]["passed"]
    assert outcome["joint"] == dict(farms=[2], passed=False)
    assert model.decisions(scores, True) == {}
