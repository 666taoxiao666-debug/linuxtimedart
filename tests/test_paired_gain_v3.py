import numpy as np
from scripts import paired_gain_v3 as model


def fixture(n, shift=1.):
    base = np.full((n, 5, 4), 100.)
    batch = dict(issue=np.arange(n), LUG=base, direct=base + shift,
                 speed=np.full_like(base, 3.), now=np.full((n, 5), 3.),
                 stations=np.zeros((n, 2)), local=np.zeros((n, 3)))
    return batch, model.contexts(batch, 1000)


def test_identity_and_fallback():
    batch, ctx = fixture(3, 0)
    weights = model.fit(batch, ctx, np.zeros((3, 4)))
    for values in model.predict(batch, ctx, weights).values():
        np.testing.assert_array_equal(values, batch["LUG"])
    assert np.all(weights["joint"] == 1)
    assert np.all(weights["support"] == 0)


def test_exposure_is_clustered():
    ids = np.array([0, 0, 1])
    x = np.array([-1., 2., 1.])
    loss, effective, rows = model.empirical(np.zeros(3, int), 2, ids, 2 * x, x)
    np.testing.assert_allclose(effective, [16 / 10, 0])
    np.testing.assert_array_equal(rows, [3, 0])
    np.testing.assert_allclose(loss[0], 1 - model.GRID)
    np.testing.assert_allclose(model.choose(loss), [2., 1.])


def test_duplication_does_not_create_support():
    b, ctx = fixture(6)
    y = np.full((6, 4), 102.)
    a = model.fit(b, ctx, y)
    new = {k: np.repeat(v, 12, axis=0) for k, v in b.items()}
    z = model.fit(new, model.contexts(new, 1000), np.repeat(y, 12, axis=0))
    np.testing.assert_array_equal(a["support"], z["support"])
    np.testing.assert_array_equal(a["joint"], z["joint"])
    assert a["support"].max() == 6
    assert (a["raw"][a["support"] > 0] == 2).all()


def test_opposite_horizons_and_missing_cells():
    b, ctx = fixture(1000)
    y = np.tile([100, 102, 100, 102], (1000, 1))
    weights = model.fit(b, ctx, y)
    p = model.predict(b, ctx, weights)
    np.testing.assert_array_equal(p["joint"][0, 0], y[0])
    assert np.ptp(p["pooled_context"]) == 0
    b["speed"][0, 0] = np.nan
    b["stations"][0, 1] = -1.5
    b["local"][0] = [900, 3, -50]
    updated = model.contexts(b, 1000)
    assert updated["gfs"][0, 0, 0] == 3
    assert updated["wind"][0, 0, 0] == 1
    assert updated["load"][0, 0, 0] == 2
    assert updated["motion"][0, 0, 0] == 1
    slot = model.cell(updated)[0, 0, 0]
    assert weights["joint"][slot] == weights["marginal"][slot]


def test_feature_partition():
    paths = model.ABLATIONS["paths"]
    assert sorted([0, *model.WEATHER, *model.STATE, *paths]) == list(range(41))
    assert set(model.ABLATIONS["no_weather"]) == {0, *paths, *model.STATE}
    assert set(model.ABLATIONS["no_state"]) == {0, *paths, *model.WEATHER}


def test_same_farm_gate():
    def farm(negative):
        comparisons = {k: {"days7": [-1 if k == negative else 1, 2]}
                       for k in model.BASELINES + model.CONTROLS}
        return {"V2": {"contrasts": comparisons}}
    farms = {k: farm(k) for k in ("solo", "direct", "tree")}
    assert model.decisions(farms, False)["replace"]["decision"] == "STOP"
    assert model.decisions(farms, True)["weather"]["decision"] == "SMOKE"
