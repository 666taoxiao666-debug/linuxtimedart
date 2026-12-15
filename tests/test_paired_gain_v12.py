import numpy as np

from scripts import paired_gain_v12 as model


def test_both_sides_and_zero_are_available():
    values = np.zeros((4, 10))
    values[0, 5] = 3
    values[1, 0:2] = 1
    values[2, [3, 6]] = 1
    action, forced = model.choose(values, 2000 * model.ACTIONS)
    np.testing.assert_array_equal(action, [-20, 5, -10, 0])
    np.testing.assert_array_equal(forced, [-20, 5, -10, 5])


def test_feedback_exact_boundary_and_per_origin_weights():
    issue = np.array([5, 0, 0, 4]) * model.v9.HOUR
    x = np.ones((4, 4, 1))
    target = np.zeros((4, 4, 10))
    target[1] = 1
    prediction = model.online(issue, x, target, [1])
    np.testing.assert_allclose(prediction[0, 0], .5 / 17)
    np.testing.assert_array_equal(prediction[0, 1:], 0)


def test_prefix_and_delay_isolation():
    rng = np.random.default_rng(42)
    n = 22
    truth = rng.normal(900, 250, size=(n, 4))
    power = rng.normal(900, 150, size=(n, 5, 4))
    forward = rng.normal(0, 1, size=(n, 5, 4, 5))
    reverse = rng.normal(0, 1, size=forward.shape)
    p = rng.dirichlet(np.ones(3), size=(n, 5, 4))
    sign = rng.choice([-1., 1.], size=power.shape)

    def predict(length):
        ref = dict(anchor=np.full(length, 900.), turbines=np.arange(length) % 3,
                   issue=np.arange(length) * model.v9.HOUR, truth=truth[:length])
        weather = {k: p[:length] for k in ("L", "LU", "LG", "LUG")}
        a = power[:length]
        return model.replay(ref, a, a, np.zeros_like(a, int), weather, sign[:length],
                            forward[:length], reverse[:length], 2050)

    full = predict(n)
    partial = predict(17)
    truth[13:] += 400
    power[:, 1] += 150
    altered = predict(n)
    for k in full:
        np.testing.assert_array_equal(full[k][:17], partial[k])
        np.testing.assert_array_equal(full[k][:18, 2:], altered[k][:18, 2:])


def test_promotion_uses_only_v1_and_tolerates_no_large_reverse():
    results = {}
    for farm in range(3):
        mae = dict(v11=10., v12=9.99, v13=9.8, v14=9.6 if farm else 10., v15=9.78, v16=9.79)
        results[farm] = dict(V1=dict(mae=mae), V2=dict(mae={}))
    choice = model.screen(results)
    assert choice["selected"] == "v13" and choice["plateau"]
