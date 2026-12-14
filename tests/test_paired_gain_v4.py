import numpy as np

from scripts import paired_gain_v4 as m


def example(n):
    base = np.full((n, 5, 4), 500.)
    z = np.zeros_like(base, dtype=int)
    hour = z + np.arange(4)
    gfs = np.where(hour < 2, 0, 2)
    return dict(issue=np.arange(n), LUG=base, direct=base + 10, hour=hour, wind=z + 1,
                load=z + 1, motion=z, gfs=gfs)


def test_exact_error_decomposition():
    e = np.arange(-5, 6)[:, None]
    c = np.arange(-3, 4)[None, :]
    for a in m.GRID:
        u, cost = m.terms(e, c, a)
        np.testing.assert_allclose(u - cost, abs(e) - abs(e - a * c))
        np.testing.assert_allclose(-u - cost, abs(e) - abs(e + a * c))


def test_reversals_veto_and_v3_replay():
    b = example(1000)
    truth = np.tile([490, 490, 510, 510], (1000, 1))
    weights = m.fit(b, truth, 2050)
    v3 = m.v3.fit(b, b, truth)
    np.testing.assert_array_equal(weights["replay3"], v3["joint"])
    w = weights["split"][m.slots(b, 2050)]
    assert np.all(w[:, :, :2] < 0) and np.all(w[:, :, 2:] > 0)
    assert np.all(weights["veto"] == np.maximum(0, weights["split"]))
    assert np.min(weights["positive"]) >= 0
    assert np.ptp(weights["no_sign"].reshape(m.DIMS), axis=1).max() == 0
    blind = weights["no_weather"].reshape(m.DIMS)
    assert np.ptp(blind, axis=0).max() == np.ptp(blind, axis=3).max() == 0


def test_identical_exposure_and_no_mass():
    b = example(4)
    y = np.full((4, 4), 490.)
    weights = m.fit(b, y, 2050)
    dup = {k: np.repeat(v, 12, axis=0) for k, v in b.items()}
    repeat = m.fit(dup, np.repeat(y, 12, axis=0), 2050)
    assert weights["support"].max() == 4
    for key in ("support", "split", "signed3"):
        np.testing.assert_array_equal(weights[key], repeat[key])
    b["direct"] = b["LUG"]
    zero = m.fit(b, y, 2050)
    assert np.all(zero["split"] == 1)


def test_correcting_and_spoiling_both_count():
    e = np.array([4., -2., 0.])
    c = np.array([-4., -3., 1.])
    result = m.direction_summary(np.ones(3, bool), e, c, -c, c)
    assert result["flips"] == 3
    assert result["corrected"] == result["spoiled"] == 1
    assert result["vs_veto_kw"] == 0
    assert result["zero_kw"] == 1 / 3


def test_reversal_gate_is_paired():
    farms = {}
    for key in ("veto", "positive", "tree"):
        stats = {k: dict(days7=[0 if k == key else 1, 2]) for k in m.BASE + m.CONTROLS}
        farms[key] = {"V2": {"contrasts": stats}}
    assert m.decisions(farms, False)["reversal"]["decision"] == "STOP"
    assert m.decisions(farms, False)["replace"]["decision"] == "PASS"
    assert m.decisions(farms, True)["replace"]["decision"] == "SMOKE"
