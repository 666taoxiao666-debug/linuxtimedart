"""Step 0: paired cross-turbine error decomposition on registered development archives."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HOUR = 3_600_000_000_000  # nanoseconds
DELAYS = (6, 9, 12, 15, 18)
SPLITS = ('V1', 'V2')
BOUNDS = {
    'Kelmarsh': ('2021-01-01', '2021-07-01', '2022-01-01'),
    'Penmanshiel': ('2020-01-01', '2020-07-01', '2021-01-01'),
    'HoT': ('2023-07-01', '2023-10-01', '2024-01-01'),
}
# Normalized Git document SHA256. Registry entries themselves hash raw npz/npy bytes.
ARCHIVES = {
    'keys': ('X2/x2_0f24875/a', 'A/registry.json', 'cc063f0116fa57f1ab1a979529e3b118a04103f9b6e47bf9427a581f5e7eb5b8'),
    'X5': ('X5/x5_e01cc6b/run', 'X5/registry.json', 'a7acc551a0a3bec40510fdd95379252d77f67cf050698f92cb525ef9cc03b288'),
    'X5b': ('X5/x5_b7018c0/mrun', 'X5/registry.json', '00c3254de323ce1b58447a11267fb3989c64be4c28d674ef7d484996f1163746'),
}
COHORT_DIR = ROOT / 'output/x2/x2_0f24875/a/A'
COHORT_SHA = {
    'Kelmarsh': '3b16371207304de9d5135d5215cc85720149b04413274290e83e7da173a157e2',
    'Penmanshiel': '38a49513cfebf6b367106b58637e3e034d640b61d51ddaecb10d698b60ceb05a',
    'HoT': '089708286efb71fc18b91782fdf2e0a85644cc96a70d72ff87a6dfa823bb20ee',
}
METRICS = ('E', 'D', 'C', 'E2', 'abs_E')
C, E2, ABS = 2, 3, 4
REPLICATES = 2000
SEED = 2024


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned_json(path, expected):
    data = path.read_bytes()
    if sha(data.replace(b'\r\n', b'\n')) != expected:
        raise ValueError(f'Document SHA256 mismatch: {path}')
    return json.loads(data)


def exact_path(root, relative):
    path = root / relative
    # Only generated development names may be opened, including below a user-supplied root.
    forbidden = r'test(?:s|ing)?|sealed|holdout|(?:Kelmarsh_2022|Penmanshiel_2021|HoT_202[45])(?:\..*)?'
    if (Path(relative).is_absolute() or '..' in path.parts
            or any(re.fullmatch(forbidden, part, re.I) for part in path.parts)
            or path.resolve() != path):
        raise ValueError(f'Redirected archive path: {path}')
    return path


def development_files(farm, split):
    if farm not in BOUNDS or split not in SPLITS:
        raise ValueError('Only registered development farms and V1/V2 are allowed')
    yield 'keys', 'keys', f'A/keys/{farm}_{split}.npz'
    for arm in ('LG', 'LUG'):
        for delay in DELAYS:
            yield f'D{delay}/{arm}', 'X5', f'D{delay}/{farm}/{arm}_d{delay}/2024/{split}.npy'
            if split == 'V2':
                for fit in ('d6', 'mix'):
                    yield f'{fit}@{delay}/{arm}', 'X5', f'X5/{farm}/{arm}_{fit}@{delay}/V2.npy'
        for state in ('A', 'D', 'C', 'Cc'):
            yield f'S_{state}/{arm}', 'X5b', f'S_{state}/{farm}/{arm}_{state}/2024/{split}.npy'


def verified_file(archives, source, relative):
    root, registry = archives[source]
    expected = registry[relative]  # never open a filename supplied by a registry
    path = exact_path(root, relative)
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f'Archive SHA256 mismatch: {relative}')
    return path


def load_keys(path, farm, split, expected):
    if farm not in BOUNDS or split not in SPLITS or path.name != f'{farm}_{split}.npz':
        raise ValueError('Development key identity mismatch')
    with np.load(path, allow_pickle=False) as pack:
        issue, machines = pack['issue'], pack['turbines']
        if issue.ndim != 1 or not issue.size or issue.dtype != np.int64 or machines.shape != issue.shape:
            raise ValueError('Invalid archived issue or turbine axis')
        for name, arr in [('issue', issue), ('turbines', machines)]:
            if sha(arr.tobytes()) != expected[name]:
                raise ValueError(f'{farm}/{split}: {name} SHA256 mismatch')
        bounds = np.array(BOUNDS[farm], dtype='datetime64[ns]').astype('int64')
        index = SPLITS.index(split)
        if (np.any(issue % HOUR) or issue.min() < bounds[index]
                or issue.max() > bounds[index + 1] - 4 * HOUR):
            raise ValueError('Origin or target outside authorized development interval')
        times = pack['times'].astype('datetime64[ns]').astype('int64')
        if not np.array_equal(times, issue[:, None] + np.arange(1, 5) * HOUR):
            raise ValueError('Target end timestamps differ from h=1..4')
        if len(np.unique(np.column_stack((issue, machines)), axis=0)) != len(issue):
            raise ValueError('Duplicate origin/turbine key')
        truth = pack['truth']
        if truth.shape != times.shape or sha(truth.tobytes()) != expected['truth']:
            raise ValueError('Frozen labels changed')
    return issue, machines, truth


def ratio(a, b):
    return float(a / b) if b > 0 else None


def decompose(errors):
    """errors[issue, machine, h]; NaN denotes an absent observation, never a zero label."""
    present = np.isfinite(errors)
    counts = present.sum(axis=1)
    eligible = counts >= 2
    total = np.nansum(errors, axis=1)
    diag = np.nansum(errors ** 2, axis=1)
    square = total ** 2
    cross = square - diag
    abs_sum = np.nansum(np.abs(errors), axis=1)
    values = np.stack((total, diag, cross, square, np.abs(total)), axis=-1)
    values[~eligible] = np.nan
    summary = {}
    for h in range(errors.shape[2]):
        keep = eligible[:, h]
        vals = values[keep, h]
        n = len(vals)
        record = {'cells': n}
        if n:
            record.update(zip(METRICS, vals.mean(axis=0).tolist()))
            denom = abs_sum[keep, h]
            nz = denom > 0
            record['noncancellation'] = float((vals[nz, ABS] / denom[nz]).mean()) if nz.any() else None
            record['zero_absolute_sum'] = int((~nz).sum())
            record['C_over_E2'] = ratio(vals[:, C].sum(), vals[:, E2].sum())
            nonzero = vals[:, E2] > 0
            record['mean_cell_C_over_E2'] = (float(np.mean(vals[nonzero, C] / vals[nonzero, E2]))
                                              if nonzero.any() else None)
            record['zero_E2'] = int((~nonzero).sum())
            # Pairwise complete, population-centered cross products, weighted by overlap.
            mask = present[keep, :, h].astype(float)
            e = np.where(mask, errors[keep, :, h], 0.)
            joint = mask.T @ mask
            sums = e.T @ mask
            correction = np.divide(sums * sums.T, joint, out=np.zeros_like(joint), where=joint > 0)
            products = e.T @ e - correction
            centered_diag = float(np.trace(products))
            centered_cross = float(2 * np.triu(products, 1).sum())
            record.update(centered_D=centered_diag / n, centered_C=centered_cross / n,
                          centered_covariance_share=ratio(centered_cross, centered_diag + centered_cross))
        summary[f'h{h + 1}'] = record
    return values, summary


def bootstrap(values, days, block, calendar):
    """Resample paired origin sums/counts, including empty UTC days on the calendar axis."""
    if calendar:
        bins = days - days.min()
        length = int(bins.max()) + 1
    else:
        length = len(days)
        bins = np.arange(length)
    counts = values[:, -1]
    if len(np.unique(bins[counts > 0])) < 5 * block:
        return None
    totals = np.zeros((length, values.shape[1]))
    np.add.at(totals, bins, values)
    starts = np.arange(length)
    def circular_sums(size):
        return sum(totals[(starts + offset) % length] for offset in range(size))
    full, tail = divmod(length, block)
    rng = np.random.default_rng(SEED)
    block_sums = circular_sums(block)
    sampled = block_sums[rng.integers(length, size=(REPLICATES, full))].sum(axis=1)
    if tail:
        sampled += circular_sums(tail)[rng.integers(length, size=REPLICATES)]
    sampled = sampled[sampled[:, -1] > 0]
    if not len(sampled):
        return None
    return sampled[:, :-1] / sampled[:, -1:]


def contrast(low, high, days):
    """low/high are pairs (LG, LUG); high/low delay families already averaged cellwise."""
    lg0, _ = low
    lg, lug = high
    delta = lg - lug
    names = ('amplify_C', 'reduce_C', 'reduce_abs_E', 'reduce_E2')
    contrasts = np.stack((lg[..., C] - lg0[..., C], delta[..., C],
                          delta[..., ABS], delta[..., E2]), axis=-1)
    keep = np.isfinite(contrasts).all(axis=-1)
    rows = np.column_stack((np.nansum(contrasts, axis=1), keep.sum(axis=1)))
    total = rows.sum(axis=0)
    if not total[-1]:
        return {'cells': 0, 'passes': False}
    means = total[:-1] / total[-1]
    result = {'cells': int(total[-1]), 'mean': dict(zip(names, means.tolist())),
              'delta_C_over_delta_E2': ratio(means[1], means[3]),
              'passes': False}
    for key, block, calendar in [('ci95_7day', 7, True), ('ci95_8origin', 8, False)]:
        samples = bootstrap(rows, days, block, calendar)
        result[key] = None
        if samples is not None:
            ci = np.quantile(samples, [.025, .975], axis=0).T
            result[key] = dict(zip(names, ci.tolist()))
            # A fraction of a reduction has no stable interpretation through zero.
            result[key]['delta_C_over_delta_E2'] = None
            if np.all(samples[:, 3] > 0):
                result[key]['delta_C_over_delta_E2'] = np.quantile(
                    samples[:, 1] / samples[:, 3], [.025, .975]).tolist()
            if calendar:
                result['passes'] = bool(np.all(ci[:3, 0] > 0))
    return result


def analyze_split(archives, farm, split, expected):
    files = iter(development_files(farm, split))
    _, source, key = next(files)
    missing = []
    try:
        path = verified_file(archives, source, key)
    except FileNotFoundError:
        return {'missing': [key], 'has_primary': False, 'passes': False}
    issue, machines, truth = load_keys(path, farm, split, expected)
    origins, origin_ix = np.unique(issue, return_inverse=True)
    units, unit_ix = np.unique(machines, return_inverse=True)
    shape = (len(origins), len(units), 4)
    counts = np.zeros((len(origins), 4), dtype=int)
    np.add.at(counts, origin_ix, np.isfinite(truth))
    arrays, arms = {}, {}
    for name, source, relative in files:
        try:
            path = verified_file(archives, source, relative)
        except FileNotFoundError:
            missing.append(relative)
            continue
        pred = np.load(path, allow_pickle=False)
        if pred.shape != truth.shape or not np.isfinite(pred[np.isfinite(truth)]).all():
            raise ValueError(f'Prediction shape or finite support mismatch: {relative}')
        errors = np.full(shape, np.nan)
        errors[origin_ix, unit_ix] = pred.astype(float) - truth.astype(float)
        arrays[name], arms[name] = decompose(errors)

    def family(states):
        if all(f'{s}/{arm}' in arrays for s in states for arm in ('LG', 'LUG')):
            return tuple(np.mean([arrays[f'{s}/{arm}'] for s in states], axis=0)
                         for arm in ('LG', 'LUG'))
        return None

    comparisons = {}
    days = origins // (24 * HOUR)
    def compare(name, low_states, high_states):
        low, high = family(low_states), family(high_states)
        if low is not None and high is not None:
            comparisons[name] = contrast(low, high, days)
    compare('X5b_truncate', ['S_A'], ['S_D'])
    compare('X5b_cycle_common_structure', ['S_D'], ['S_Cc'])
    prefixes = ('D', 'd6@', 'mix@') if split == 'V2' else ('D',)
    for prefix in prefixes:
        states = [f'{prefix}{delay}' for delay in DELAYS]
        compare(f'{prefix}_high_low', states[:2], states[2:])
    primary = ('X5b_truncate', 'D_high_low')
    has_primary = all(name in comparisons for name in primary)
    primary_results = [comparisons[name] for name in primary if name in comparisons]
    failed = any(item.get('ci95_7day') is not None and not item['passes'] for item in primary_results)
    estimable = has_primary and all(item.get('ci95_7day') is not None for item in primary_results)
    return {'origins': len(origins), 'machine_windows': len(issue), 'observed_units': units.tolist(),
            'online_count_histogram': np.bincount(counts.ravel()).tolist(), 'arms': arms,
            'missing': missing, 'comparisons': comparisons, 'has_primary': has_primary,
            'passes': False if failed else (True if estimable else None)}


def decision(farms):
    # Availability, never outcomes, decides between the two previously exposed splits.
    for split in ('V2', 'V1'):
        if all(farms[f][split]['has_primary'] for f in BOUNDS):
            passed = [f for f in BOUNDS if farms[f][split]['passes']]
            undecided = sum(farms[f][split]['passes'] is None for f in BOUNDS)
            proceed = len(passed) >= 2
            if not proceed and len(passed) + undecided >= 2:
                proceed = None
            return {'split': split, 'passing_farms': passed, 'continue_probability': proceed}
    return {'split': None, 'passing_farms': [], 'continue_probability': None}


def write_json(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def run(logs):
    logs = Path(logs).resolve(strict=True)
    out = exact_path(logs, 'latency_voi_v1/step0')
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'launch.json', {'script_sha256': sha(Path(__file__).read_bytes()),
               'archives': ARCHIVES, 'cohort_sha256': COHORT_SHA, 'splits': SPLITS,
               'scope': 'previously exposed development only', 'replicates': REPLICATES, 'seed': SEED})
    try:
        archives = {}
        for source, (folder, registry, expected) in ARCHIVES.items():
            root = exact_path(logs, folder)
            archives[source] = root, pinned_json(exact_path(root, registry), expected)
        farms = {}
        for farm in BOUNDS:
            keys = pinned_json(COHORT_DIR / f'{farm}_cohorts.json', COHORT_SHA[farm])['keys']
            farms[farm] = {split: analyze_split(archives, farm, split, keys[split]) for split in SPLITS}
        gate = decision(farms)
        results = {'scope': 'previously exposed exploratory development', 'farms': farms, 'decision': gate}
        write_json(out / 'results.json', results)
        summary = ['# Step 0 共同误差验货', '', 'V1 和 V2 均为既往暴露的开发段。', '',
                   '| 风场 | 开发段 | 截短对照 | 高低延迟对照 | 缺文件数 |',
                   '| --- | --- | --- | --- | --- |']
        for farm, splits in farms.items():
            for split, record in splits.items():
                gates = record.get('comparisons', {})
                labels = []
                for name in ('X5b_truncate', 'D_high_low'):
                    item = gates.get(name, {})
                    labels.append('不可估' if item.get('ci95_7day') is None else
                                  ('通过' if item['passes'] else '未达标'))
                summary.append(f"| {farm} | {split} | {' | '.join(labels)} | {len(record['missing'])} |")
        verdict = {None: '证据不足', True: '进入概率层', False: '停止概率层'}[gate['continue_probability']]
        summary += ['', f"主判段 {gate['split']}，通过 {len(gate['passing_farms'])} 场。{verdict}。"]
        with (out / 'SUMMARY.md').open('x', encoding='utf-8') as stream:
            stream.write('\n'.join(summary) + '\n')
        write_json(out / 'completed.json', {'status': 'COMPLETED', 'decision': gate,
                   'results_sha256': sha((out / 'results.json').read_bytes())})
        return results
    except Exception as exc:
        write_json(out / 'completed.json', {'status': 'FAILED', 'error': str(exc)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', required=True, type=Path)
    run(parser.parse_args().logs)
