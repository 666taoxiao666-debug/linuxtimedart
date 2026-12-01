import copy

import numpy as np
import pandas as pd
import pytest

from scripts import run_g1k as g


CFG = g.x1.read(g.PROTOCOL)


def hourly():
    hours = np.arange(85)
    angle = np.zeros((85, 2))
    power = np.full_like(angle, 100.)
    return hours, angle, power, np.zeros(85)


def tables(h, a, p, forecast):
    return g.causal_tables(h, a, p, forecast, -1, 65, 200., CFG)


def test_forecast_inputs_are_invariant_to_future_missingness_and_targets():
    h, a, p, f = hourly()
    a[55] = [0.,90.]
    obs, table = tables(h,a,p,f)
    np.testing.assert_allclose(obs[55], 45.)
    a[56:] += 70
    p[56] = [150.,50.]
    p[60,1] = np.nan
    changed, after = tables(h,a,p,f)
    np.testing.assert_array_equal(changed[:56],obs[:56])
    np.testing.assert_array_equal(after[:56],table[:56])
    np.testing.assert_allclose(after[55], 1.)


def test_sector_threshold_fallback_cold_start_and_frozen_evaluation():
    h, a, p, f = hourly()
    a[1] = [65.,65.]
    f[1] = 65.  # Hold calibration fixed while testing the sector-count boundary.
    p[1] = [40.,160.]
    obs, table = tables(h,a,p,f)
    assert np.isnan(obs[0]) and np.isnan(table[0]).all()
    # One sample in a different sector, then 49 or 50 in the same sector.
    s = g.sector_number(obs,12)
    assert len(set(s[2:52])) == 1 and s[1] != s[2]
    np.testing.assert_allclose(table[51,0,s[2]], (.4+49)/50)
    np.testing.assert_allclose(table[52,0,s[2]], 1.)
    np.testing.assert_allclose(table[52,0,s[1]], (.4+50)/51)
    p[66:] *= .25
    _, later = tables(h,a,p,f)
    for t in (65,66,84):
        np.testing.assert_array_equal(later[t],table[65])


def test_timestamp_and_real_rotated_sibling_features():
    issue = np.arange(3)
    static = dict(xy=np.array([[0.,0.],[0.,100.]]), rotor=np.array([50.,50.]))
    geos = g.i0.geometries(static, dict(max_distance_rotor_diameters=10,rotation_deg=90,permutation_seed=0), 0)
    args = (np.array([0.,0.,np.nan]), np.zeros((3,5)), np.zeros(3,int), np.ones((3,12)), geos, 15)
    with pytest.raises(ValueError,match='issue-hour'):
        g.new_columns(issue,issue+1,*args)
    extra = g.new_columns(issue,issue,*args)
    base = np.arange(12,dtype=np.float32).reshape(3,4)
    matrices = {a:g.arm_input(base,extra,a) for a in g.ARMS}
    assert [m.shape[1]-4 for m in matrices.values()] == [0,18,27,36,36]
    for child,parent in [('B_vec','B0'),('sector','B_vec'),('geometry','sector'),('rot90','sector')]:
        width = matrices[parent].shape[1]-1
        np.testing.assert_array_equal(matrices[child][:,:width],matrices[parent][:,:-1])
        np.testing.assert_array_equal(matrices[child][:,-1],base[:,-1])
    assert extra['geometry'][0,0] != extra['rot90'][0,0]
    assert np.isnan(extra['geometry'][2,0]) and np.isfinite(base).all()


def test_hourly_uses_six_ticks_and_circular_mean():
    time = pd.date_range('2018-01-01',periods=12,freq='10min',tz='UTC')
    ticks = pd.DataFrame({'time':time,'power':100.,'angle':np.tile([359.,1.],6)})
    ticks.loc[6,'power'] = np.nan
    h = g.aggregate_ticks([ticks])
    assert h.index[0] == time[6] and h.power.iloc[0] == 100 and np.isnan(h.power.iloc[1])
    np.testing.assert_allclose(g.i0.wrap180(h.angle),0,atol=1e-8)


def test_selection_decisions_and_hot_reporting_only():
    assert g.choose_arms(dict(B_vec=2,sector=3),dict(B0=4,B_vec=3,sector=2)) == ('sector','B_vec')
    passes = dict(status='completed',passes=dict(geometry=True,veto=False,direction=True))
    results = {f:copy.deepcopy(passes) for f in ('Kelmarsh','Penmanshiel','HoT')}
    results['HoT']['passes']['veto'] = True
    assert g.decision(results,CFG)=='几何晋级'
    results['Kelmarsh']['passes']['veto']=True
    assert g.decision(results,CFG)=='方向晋级'
    results['Penmanshiel']['passes']['direction']=False
    assert g.decision(results,CFG)=='未满足两场联合晋级条件'
    results['Penmanshiel']['status']='failed'
    assert g.decision(results,CFG)=='不可估'
