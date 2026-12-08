"""Step 0 checks using only a generated development archive."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import run_step0_coerror as step


def test_decomposition_matches_explicit_pairs_with_changing_membership():
    e = np.array([[1, -1, np.nan], [2, 4, 1], [3, np.nan, 2],
                  [np.nan, 2, np.nan], [0, 0, 0]], dtype=float)
    values, records = step.decompose(e[:, :, None])
    valid = np.isfinite(e).sum(axis=1) >= 2
    data = e[valid]
    pair_cross, centered = 0., 0.
    for i in range(3):
        for j in range(i):
            pair = data[np.isfinite(data[:, [i, j]]).all(axis=1)]
            x, y = pair[:, i], pair[:, j]
            pair_cross += 2 * np.sum(x * y)
            centered += 2 * np.sum((x - x.mean()) * (y - y.mean()))
    stats = records['h1']
    assert stats['C'] == pytest.approx(pair_cross / len(data))
    assert stats['centered_C'] == pytest.approx(centered / len(data))
    centered_d = sum(np.nansum((col - np.nanmean(col)) ** 2) for col in data.T)
    assert stats['centered_covariance_share'] == pytest.approx(centered / (centered_d + centered))
    assert stats['C_over_E2'] == pytest.approx(stats['C'] / stats['E2'])
    np.testing.assert_allclose(values[valid, 0, 1] + values[valid, 0, 2], values[valid, 0, 3])
    assert np.isnan(values[~valid]).all()
    assert stats['noncancellation'] == pytest.approx(2 / 3)
    assert stats['zero_absolute_sum'] == 1
    assert stats['zero_E2'] == 2


def test_calendar_blocks_match_explicit_calendar_with_empty_days():
    days = np.repeat(np.delete(np.arange(46), [4, 8, 9, 10]), 2)
    counts = 1 + np.arange(len(days)) % 4
    values = np.column_stack((days * counts, counts))
    draws = step.bootstrap(values, days, 7, True)[:, 0]
    rng = np.random.default_rng(step.SEED)
    full, extra = divmod(46, 7)
    starts = rng.integers(46, size=(2000, full))
    tails = rng.integers(46, size=2000)
    for i in (0, 99, 1999):
        day_ids = np.r_[((starts[i, :, None] + np.arange(7)) % 46).ravel(),
                        (tails[i] + np.arange(extra)) % 46]
        weights = np.bincount(day_ids, minlength=46)[days] * counts
        assert draws[i] == pytest.approx(np.average(days, weights=weights))
    assert step.bootstrap(values[:6], days[:6], 7, True) is None


def document(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    step.write_json(path, data)
    return step.sha(path.read_bytes().replace(b'\r\n', b'\n'))


@pytest.fixture
def archive(tmp_path, monkeypatch):
    logs = tmp_path / 'logs'
    cohort_dir = tmp_path / 'cohorts'
    monkeypatch.setattr(step, 'COHORT_DIR', cohort_dir)
    registries = {name: {} for name in step.ARCHIVES}
    for farm, bounds in step.BOUNDS.items():
        keys = {}
        for index, split in enumerate(step.SPLITS):
            start = np.datetime64(bounds[index], 'ns').astype('int64')
            issue = np.repeat(start + np.arange(42) * 24 * step.HOUR, 2)
            units = np.tile([0, 1], 42)
            truth = np.zeros((len(issue), 4), dtype=np.float32)
            times = issue[:, None] + np.arange(1, 5) * step.HOUR
            keys[split] = {k: step.sha(v.tobytes()) for k, v in
                           [('issue', issue), ('turbines', units), ('truth', truth)]}
            for name, src, relative in step.development_files(farm, split):
                path = logs / step.ARCHIVES[src][0] / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                if src == 'keys':
                    np.savez(path, issue=issue, turbines=units, truth=truth, times=times)
                else:
                    state, arm = name.split('/')
                    amplified = state in ('S_D', 'D12', 'D15', 'D18')
                    np.save(path, truth + (3 if amplified and arm == 'LG' else 1))
                registries[src][relative] = step.sha(path.read_bytes())
        pin = document(cohort_dir / f'{farm}_cohorts.json', {'keys': keys})
        monkeypatch.setitem(step.COHORT_SHA, farm, pin)
    for src, (folder, reg, _) in list(step.ARCHIVES.items()):
        pin = document(logs / folder / reg, registries[src])
        monkeypatch.setitem(step.ARCHIVES, src, (folder, reg, pin))
    return logs


def test_full_run_reads_only_development_and_never_overwrites(archive, monkeypatch):
    opened = []
    real_load = np.load
    def record(path, **kwargs):
        opened.append(Path(path).name)
        return real_load(path, **kwargs)
    monkeypatch.setattr(np, 'load', record)
    result = step.run(archive)
    assert all(name in ('V1.npy', 'V2.npy') or name.endswith(('_V1.npz', '_V2.npz')) for name in opened)
    assert result['decision'] == dict(split='V2', passing_farms=list(step.BOUNDS), continue_probability=True)
    rec = result['farms']['HoT']['V2']['comparisons']['X5b_truncate']
    assert rec['ci95_7day']['reduce_C'] == [16, 16]
    assert rec['ci95_8origin']['reduce_abs_E'] == [4, 4]
    assert rec['delta_C_over_delta_E2'] == .5
    out = archive / 'latency_voi_v1/step0'
    assert {p.name for p in out.iterdir()} == {'launch.json', 'completed.json', 'SUMMARY.md', 'results.json'}
    assert json.loads((out / 'completed.json').read_bytes())['results_sha256'] == step.sha((out / 'results.json').read_bytes())
    with pytest.raises(FileExistsError):
        step.run(archive)


def test_missing_split_and_hash_failure(archive):
    folder = archive / step.ARCHIVES['X5b'][0]
    (folder / 'S_A/HoT/LG_A/2024/V2.npy').unlink()
    assert step.run(archive)['decision']['split'] == 'V1'
    root = archive / step.ARCHIVES['keys'][0]
    reg = step.ARCHIVES['keys'][1]
    path = root / 'A/keys/HoT_V1.npz'
    with path.open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='SHA256'):
        step.verified_file({'keys': (root, json.loads((root / reg).read_bytes()))}, 'keys', 'A/keys/HoT_V1.npz')
    with pytest.raises(ValueError, match='SHA256'):
        step.pinned_json(root / reg, '0' * 64)


@pytest.mark.parametrize('bad', ['HoT_2024', 'train', '../V1', 'V3'])
def test_path_allowlist_precedes_io(tmp_path, bad):
    with pytest.raises(ValueError):
        list(step.development_files('HoT', bad))
    with pytest.raises(ValueError):
        step.exact_path(tmp_path, 'HoT_2025/sample.npy')


@pytest.mark.parametrize('problem', ['cross_end', 'wrong_target', 'duplicate', 'label_hash', 'issue_hash'])
def test_key_validation(tmp_path, problem):
    issue = np.repeat(np.datetime64('2023-10-01', 'ns').astype('int64'), 2)
    if problem == 'cross_end':
        issue[:] = np.datetime64('2023-12-31T21', 'ns').astype('int64')
    units = np.array([0, 0 if problem == 'duplicate' else 1])
    truth = np.ones((2, 4))
    times = issue[:, None] + np.arange(1, 5) * step.HOUR
    if problem == 'wrong_target':
        times[:, 0] += step.HOUR
    path = tmp_path / 'HoT_V2.npz'
    np.savez(path, issue=issue, turbines=units, truth=truth, times=times)
    expected = {k: step.sha(v.tobytes()) for k, v in [('issue', issue), ('turbines', units), ('truth', truth)]}
    if problem in ('issue_hash', 'label_hash'):
        expected['issue' if problem == 'issue_hash' else 'truth'] = '0' * 64
    with pytest.raises(ValueError):
        step.load_keys(path, 'HoT', 'V2', expected)


def test_gate_does_not_select_better_outcomes():
    farms = {f: {'V1': {'has_primary': True, 'passes': True},
                 'V2': {'has_primary': True, 'passes': f == 'HoT'}} for f in step.BOUNDS}
    assert step.decision(farms)['continue_probability'] is False
    farms['Kelmarsh']['V2']['passes'] = True
    assert step.decision(farms)['continue_probability'] is True
    farms['Kelmarsh']['V2']['passes'] = None
    assert step.decision(farms)['continue_probability'] is None
    for s in step.SPLITS:
        farms['HoT'][s]['has_primary'] = False
    assert step.decision(farms)['continue_probability'] is None
