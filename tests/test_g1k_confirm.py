from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_g1k_confirm as c


CFG = c.x1.read(c.PROTOCOL)
SMALL = dict(CFG, statistics=dict(CFG['statistics'], replicates=100))


def test_paired_seed_losses_relative_denominator_and_direction_strata():
    pytest.importorskip('fcntl', reason='Shared paired statistics module targets Linux')
    shape = (16, 4)
    truth = np.zeros(shape)
    preds = {arm: {seed: np.full(shape, value) for seed, value in zip(CFG['seeds'], values)}
             for arm, values in [('B0', (1, 10, 100)), ('B_vec', (1, 9, 97)), ('sector', (-2, 9, 90))]}
    issue = np.repeat(np.arange(8), 2)
    vec = np.zeros((len(issue), 18))
    vec[0, 10] = -30
    vec[1, 10] = np.nan
    vec[2:6, 14] = 30
    vec[:, 15] = 29.999
    changes = c.angle_changes(vec)
    result = c.assess(preds, truth, issue, changes, SMALL, 30)
    main = result['full']['sector_vs_B0']
    assert main['gain_kw'] == pytest.approx(10/3)
    assert main['relative_gain'] == pytest.approx(10/111)
    assert [main['seeds'][s]['gain_kw'] for s in CFG['seeds']] == [-1, 1, 10]
    assert result['primary_criteria'] == dict(relative_gain=True, positive_ci=True, all_seeds_positive=False)
    h1 = result['by_h'][1]
    assert (h1['i0_change']['valid_points'], h1['i0_change']['selected_points']) == (15, 1)
    assert (h1['gfs_change']['selected_points'], h1['gfs_change']['issues']) == (4, 2)
    assert h1['i0_change']['comparisons']['sector_vs_B0']['ci95_low'] is None
    assert result['by_h'][2]['gfs_change']['selected_points'] == 0
    del preds['sector'][2025]
    with pytest.raises(ValueError, match='incomplete paired seeds'):
        c.assess(preds, truth, issue, changes, SMALL, 30)


def test_primary_gate_unrounded_boundaries():
    gate = dict(relative_gain=.01, ci95_low=.001)
    assert all(c.primary_criteria(gate, [1, 2, 3], .01).values())
    assert not c.primary_criteria(dict(gate, relative_gain=np.nextafter(.01, 0)), [1, 2, 3], .01)['relative_gain']
    assert not c.primary_criteria(dict(gate, ci95_low=0), [1, 2, 3], .01)['positive_ci']
    assert not c.primary_criteria(gate, [1, 2, 0], .01)['all_seeds_positive']


def test_reference_cutoff_is_strict_and_uses_v2():
    y = {s: np.zeros((8, 4)) for s in c.EVAL}
    reference = {s: np.full((8, 4), 200.) for s in c.EVAL}
    pred = dict(V1=reference['V1']+5, V2=reference['V2']-1)
    result = c.reference_check(pred, reference, y, 'B0/2026', .005)
    assert result['V1']['max_abs_difference_kw'] == 5
    pred['V2'] += 2.001
    with pytest.raises(ValueError, match='B0/2026.*V2'):
        c.reference_check(pred, reference, y, 'B0/2026', .005)


def test_requires_matching_successful_smoke(tmp_path):
    folder = tmp_path/'smoke'
    folder.mkdir()
    ident = dict(commit='abc', script_sha256='s', protocol_sha256='p')
    for name in ['registry', 'results']:
        c.i0.save(folder/f'{name}.json', {})
    c.i0.save(folder/'completed.json', dict(identity=ident, status='COMPLETED',
                                            registry_sha256=c.i0.digest(folder/'registry.json'),
                                            results_sha256=c.i0.digest(folder/'results.json')))
    c.require_smoke(tmp_path, ident)
    with pytest.raises(ValueError, match='successful smoke'):
        c.require_smoke(tmp_path, dict(ident, commit='other'))
    c.i0.save(folder/'results.json', dict(changed=True))
    with pytest.raises(ValueError, match='Hash mismatch'):
        c.require_smoke(tmp_path, ident)


def test_budget_kills_worker_and_preserves_failed_receipt(tmp_path, monkeypatch):
    import time

    protocol = tmp_path/'protocol.json'
    c.i0.save(protocol, dict(CFG, minutes=dict(smoke=0.001, train=90)))
    monkeypatch.setattr(c, 'PROTOCOL', protocol)
    monkeypatch.setattr(c.sys, 'argv', ['runner', 'smoke', '--base', str(tmp_path), '--data-root', str(tmp_path)])
    monkeypatch.setattr(c.subprocess, 'check_output', lambda *a, **kw: 'abc')
    context = c.multiprocessing.get_context('spawn')
    worker = context.Process(target=time.sleep, args=(60,))
    monkeypatch.setattr(c.multiprocessing, 'get_context',
                        lambda name: SimpleNamespace(Process=lambda **kwargs: worker))
    with pytest.raises(c.i0.OverBudget):
        c.main()
    assert not worker.is_alive()
    receipt = c.x1.read(tmp_path/'smoke/failed.json')
    assert receipt['type'] == 'OverBudget' and receipt['retry'] is False
    assert not (tmp_path/'smoke/completed.json').exists()
    with pytest.raises(FileExistsError):
        c.main()


def test_three_arm_real_fits_and_formal_replay(tmp_path, monkeypatch):
    """Run both farm paths on the same synthetic slice, then break each reference independently."""
    pytest.importorskip('fcntl', reason='Shared paired statistics module targets Linux')
    pytest.importorskip('lightgbm')
    feature_cfg = c.x1.read(c.g.PROTOCOL)
    feature_cfg['fit']['threads'] = 1
    rng = np.random.default_rng(314)
    packs, base, extra = {}, {}, {}
    for split, n in [('train', 120), ('V1', 24), ('V2', 32)]:
        x = np.column_stack([rng.normal(size=(n, 3)), np.arange(n) % 3]).astype(np.float32)
        base[split] = x
        extra[split] = dict(B_vec=rng.normal(size=(n, 18)), sector=rng.normal(size=(n, 9)))
        packs[split] = dict(issue=np.arange(n, dtype=np.int64), turbines=x[:, -1].astype(int),
                            truth=np.tile(10*x[:, :1], (1, 4)), x50=None)
    monkeypatch.setattr(c.wjb, 'load_dev', lambda *a: ({s: p.copy() for s, p in packs.items()}, {}, None))
    monkeypatch.setattr(c.i0, 'smoke_subset', lambda p, farm, packs, preds, x2: (packs, preds))
    for name in ('static_table', 'load_uv', 'load_scaler'):
        monkeypatch.setattr(c.i0, name, lambda *a: {})
    monkeypatch.setattr(c.g, 'prepare_features', lambda *a: (base, extra, {}))
    params = c.x1.read(c.ROOT/'configs/x1_protocol.json')['lightgbm']
    params.update(n_estimators=12, early_stopping_rounds=3)
    cells = {a: dict(selected=1, grid=[{}, dict(leaves=7+i, child=2+i)]) for i, a in enumerate(CFG['arms'])}
    farm = 'Kelmarsh'
    old = {farm: dict(grids=cells, baseline_seed_range_kw=.309)}
    refs = SimpleNamespace(keys=lambda f, s: packs[s])
    args = SimpleNamespace(logs=tmp_path, data_root=tmp_path, mode='smoke')
    archive = c.i0.Store(tmp_path/'previous')
    inputs = ({}, dict(lightgbm=params), {}, {}, refs, old, archive.registry)
    cfg = dict(SMALL, g1k_train_dir='previous')

    def run(out):
        return c.fit_farm(args, cfg, feature_cfg, inputs, farm, dict(rated=100), c.i0.Store(tmp_path/out))

    smoke = run('smoke')
    archives = {}
    for split in c.EVAL:
        with np.load(tmp_path/'smoke'/farm/f'{split}.npz') as z:
            archives[split] = {k: z[k] for k in z.files}
        data = archives[split]
        assert data['seeds'].tolist() == [2024, 2025, 2026] and data['horizons'].tolist() == [1, 2, 3, 4]
        assert not np.array_equal(data['B0_2024'], data['B0_2025'])
        keys = {k: data[k] for k in ('issue', 'turbines', 'truth')}
        archive.put(f'{farm}/{split}.npz', **keys, **{a: data[f'{a}_2024'] for a in CFG['arms']})
    refs.preds = lambda f, arm, split, seeds: [archives[split][f'B0_{seeds[0]}']]
    args.mode = 'train'
    formal = run('formal')
    assert smoke['fits'] == formal['fits']
    assert len(formal['references']) == 6
    assert all(v['V2']['max_abs_difference_kw'] == 0 for v in formal['references'].values())
    for i, arm in enumerate(CFG['arms']):
        assert formal['fits'][arm][2026]['leaves'] == 7+i
        assert len(formal['fits'][arm][2026]['best_iterations']) == 4

    archives['V2']['B0_2026'] += 1000
    with pytest.raises(ValueError, match='B0/2026/X2_LUG'):
        run('bad_seed')
    key = f'{farm}/V2.npz'
    altered = dict(keys, truth=keys['truth'][::-1])
    archive.put(key, **altered, **{a: archives['V2'][f'{a}_2024'] for a in CFG['arms']})
    with pytest.raises(ValueError, match='G1K keys or labels differ'):
        run('bad_keys')
