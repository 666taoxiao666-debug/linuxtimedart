import sys

import numpy as np
import pytest

from scripts import run_peer_power_v8_v10 as m


CFG = m.i0.read(m.CONFIG)


@pytest.mark.parametrize("n", [8, 9, 10])
def test_smoke(n):
    assert m.smoke(CFG, n)["synthetic_only"]


def test_embargo_and_future():
    t = np.arange(10).astype("datetime64[h]").astype("datetime64[ns]")
    pred = np.zeros((3, 10, 4))
    y = np.ones((10, 4)) * 20
    before = m.fit(pred, np.ones_like(pred), y, t, "1970-01-01T13", 2000., CFG)
    np.testing.assert_allclose(before, [.01] * 3)
    y[9] = np.nan
    after = m.fit(pred, np.ones_like(pred), y, t, "1970-01-01T13", 2000., CFG)
    np.testing.assert_array_equal(before, after)
    y[8] = np.nan
    with pytest.raises(ValueError):
        m.fit(pred, np.ones_like(pred), y, t, "1970-01-01T13", 2000., CFG)


def test_ramp_sign_and_bounds():
    p = np.tile([0., 400., 500., 1000.], (3, 2, 1))
    a = np.full(2, 500.)
    x = m.design(p, a, 1000., CFG)
    np.testing.assert_allclose(x["amplitude"][0, 0], [-1., -1/3, 0., 1.])
    coef = {k: np.full(3, .03) for k in x}
    out = m.correct(p, a, 1000., CFG, coef)
    np.testing.assert_allclose(out["amplitude"][0, 0], [-30, 390, 500, 1030])
    np.testing.assert_allclose(out["naive"][0, 0], [-100, 380, 500, 1100])
    coef["offset"][0] = .06
    with pytest.raises(ValueError):
        m.correct(p, a, 1000., CFG, coef)


def test_rotation():
    a = np.arange(36.).reshape(3, 3, 4)
    t, d = 2*a, 4*a
    r = m.ensemble(9, a, t, d)
    for s in range(3):
        np.testing.assert_allclose(r["triple"][s], (a[s]+t[(s+1)%3]+d[(s+2)%3])/3)
        np.testing.assert_allclose(r["extra_v4"][s], (a[s]+t[(s+1)%3]+t[(s+2)%3])/3)
        np.testing.assert_allclose(r["same_seed"][s], (a[s]+t[s]+d[s])/3)


def test_one_deployment_and_omissions():
    a = np.arange(36.).reshape(3, 3, 4)
    out = m.ensemble(10, a, 2*a, -a)
    assert out["six"].shape == (1, 3, 4)
    np.testing.assert_allclose(out["six"][0], np.concatenate((a, 2*a)).mean(0))
    np.testing.assert_allclose(out["no_time"], 0.)
    for s in range(3):
        np.testing.assert_allclose(out["omitted"][s], 1.5*np.delete(a, s, 0).mean(0))


def test_reject_bad_member():
    a = np.ones((3, 20, 4))
    with pytest.raises(ValueError):
        m.ensemble(11, a, a, a)
    with pytest.raises(ValueError):
        m.ensemble(9, a, a, a[:2])
    with pytest.raises(ValueError):
        m.ensemble(10, a, a*np.nan, a)


@pytest.mark.skipif(sys.platform == "win32", reason="Shared paired statistics depend on Linux fcntl")
def test_one_vs_three_scores():
    y = np.arange(160.).reshape(40, 4)
    p = dict(truth=y, issue=np.arange(40))
    other = y + np.array([2., 3., 4.])[:, None, None]
    ref = m.i0.read(m.parent.PROTOCOL)
    result = m.scores(y[None] + 1, other, p, 2050., ref)
    np.testing.assert_allclose(result["gains_by_reference_kw"], [1., 2., 3.])
    assert result["candidate"]["mae"] == 1
    assert result["paired"]["gain_kw"] == 2
    assert result["passed"] and "gains_by_seed_kw" not in result
