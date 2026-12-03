"""Choose a frozen X5 power forecast using only pre-issue wind changes on V2."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.prepare_g1_batches import CUTOFF, interpolate_leads

PROTOCOL = 'docs/review/forecast-cycle-selection-v1.md'
PROTOCOL_SHA = 'f31b2a6b56bc2a88dda284e22dfb42cbef82296cb997b128d47e3649e1da9668'
FARMS = ('Kelmarsh', 'Penmanshiel', 'HoT')
METHODS = ('latest', 'farm', 'station', 'half')
NS_HOUR = 3_600_000_000_000
HOUR = np.timedelta64(1, 'h')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f'File identity differs: {path}')
    return path


def read_json(path, expected=None):
    # Git may check out registered JSON documents with Windows line endings.
    data = path.read_bytes()
    if expected and hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest() != expected:
        raise ValueError(f'Document identity differs: {path}')
    return json.loads(data)


def save(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def key_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def indices(axis, expected):
    if axis.ndim != 1 or not len(axis) or np.any(axis[1:] <= axis[:-1]):
        raise ValueError('Development time axis is empty, duplicated or unordered')
    ix = np.searchsorted(axis, expected)
    if np.any(ix == len(axis)) or not np.array_equal(axis[ix], expected):
        raise ValueError('Missing development time on the frozen observation axis')
    return ix


def upwind(direction, distance, bearing):
    direction = np.where((direction >= 0) & (direction <= 360), direction, np.nan)
    wind_from = direction[:, np.argmin(distance)].copy()
    for row in np.flatnonzero(~np.isfinite(wind_from)):
        valid = np.radians(direction[row, np.isfinite(direction[row])])
        if valid.size:
            s, c = np.sin(valid).mean(), np.cos(valid).mean()
            if np.hypot(s, c) > 1e-12:
                wind_from[row] = np.degrees(np.arctan2(s, c))
    angle = np.abs((bearing[None, :] - wind_from[:, None] + 180) % 360 - 180)
    return (angle <= 60) & (distance[None, :] >= 20)


def choose(obs_delta, direction, distance, bearing, forecast_delta, target_ok):
    """One decision per origin; forecast_delta axis 0 is newest then previous cycle."""
    n, sites = obs_delta.shape
    if (
        forecast_delta.shape != (2, n, sites)
        or direction.shape != (n, sites - 1)
        or bearing.shape != (sites - 1,)
        or distance.shape != bearing.shape
        or target_ok.shape != (n, 4)
    ):
        raise ValueError('Site, cycle or horizon dimensions differ')
    errors = np.abs(forecast_delta - obs_delta)
    farm = errors[:, :, 0]
    farm_valid = np.isfinite(farm).all(axis=0)
    valid_sites = upwind(direction, distance, bearing) & np.isfinite(errors[:, :, 1:]).all(axis=0)
    count = valid_sites.sum(axis=1)
    station = np.where(valid_sites, errors[:, :, 1:], 0).sum(axis=2) / np.maximum(count, 1)
    farm_old = farm_valid & (farm[1] < farm[0])
    combined = (farm + station) / 2
    station_old = np.where(count > 0, farm_valid & (combined[1] < combined[0]), farm_old)
    return dict(
        farm_history_ok=farm_valid,
        valid_stations=count,
        target_ok=target_ok,
        farm_old=target_ok & farm_old[:, None],
        station_old=target_ok & station_old[:, None],
        fallback=np.select(
            [~target_ok, ~farm_valid[:, None], count[:, None] == 0],
            ['target_unavailable', 'farm_history_unavailable', 'no_upwind_station'],
            default='none',
        ),
    )


def cached_forecasts(hours, caches, sites):
    cycles = (hours.astype(np.int64) - 6) // 6 * 6
    cycles = np.stack((cycles, cycles - 6)).astype('datetime64[h]')
    delta = np.full((2, len(hours), sites), np.nan)
    valid = np.zeros((2, len(hours), 4), bool)
    for version, times in enumerate(cycles):
        unique, inverse = np.unique(times, return_inverse=True)
        for group, cycle in enumerate(unique):
            key = str(cycle).replace('-', '').replace('T', '')
            if cycle + 18 * HOUR >= CUTOFF:
                continue
            hits = [cache for cache in caches if key in cache]
            if not hits:
                continue
            if len(hits) != 1:
                raise ValueError(f'Duplicate cached cycle {key}')
            values = hits[0][key]
            if values.shape != (6, sites):
                raise ValueError(f'Forecast site/lead order differs at {key}')
            ix = np.flatnonzero(inverse == group)
            age = ((hours[ix] - cycle) / HOUR).astype(int)
            for i, a in zip(ix, age):
                wind, mask, _ = interpolate_leads(values, a + np.array([-2, -1, 1, 2, 3, 4]))
                delta[version, i] = np.where(mask[:2].all(axis=0), wind[1] - wind[0], np.nan)
                valid[version, i] = mask[2:, 0].astype(bool)
    return cycles, delta, valid.all(axis=0)


def slope_vector(rules):
    # Stored observation = (raw - a)/b; the intercept cancels in the hourly change.
    if any(r['method'] not in ('rma', 'offset') for r in rules):
        raise ValueError('An original observation series cannot be recovered')
    slopes = np.array([r['b'] for r in rules], dtype=float)
    if not np.isfinite(slopes).all() or np.any(slopes <= 0):
        raise ValueError('Invalid frozen calibration')
    return slopes


def station_geometry(stations):
    geo = np.array([[s['distance_km'], s['bearing_deg']] for s in stations], dtype=float)
    if not np.isfinite(geo).all() or np.any(geo[:, 0] < 0):
        raise ValueError('Incomplete station geometry')
    return geo.T


def g1_observations(farm, folder, hours, meta, calibration):
    if farm == 'Kelmarsh':
        catalog = read_json(
            ROOT / 'configs/kelmarsh_upstream_protocol_v32.json',
            'b9fbdce22a83dd0e5128aa3d9a489cbcb725c4f298f2feba6fe15f028f7a3588',
        )['data']['upstream']['stations']
    else:
        catalog = read_json(
            ROOT / 'output/kelmarsh_hourly/d2_feasibility_v34_r2/part_A.json',
            'f68db4f1812bd2d13f9e497f1ab98c4ded3839d686099a887ab42f010a4e9cf4',
        )['midas']['stations']
    ids = calibration['stations'][1:]
    stations = [s for s in catalog if s['src_id'] in ids]
    if calibration['stations'][0] != 'farm' or [s['src_id'] for s in stations] != ids:
        raise ValueError('Observation order differs from GFS point preparation')
    path = verify(folder / 'val_diagnostics.npz', meta['artifacts']['val_diagnostics.npz'])
    with np.load(path, allow_pickle=False) as data:
        ix = indices(data['issue'], hours.astype('datetime64[ns]').astype(np.int64))
        # Diagnostic history contains t-3, t-2, t-1 in its last axis, in float64.
        farm_obs = np.where(data['oF_mask'][ix] > 0, data['oF'][ix], np.nan)
        station_obs = np.where(data['oS_mask'][ix] > 0, data['oS'][ix], np.nan)
        pair = np.concatenate((farm_obs[:, None, -2:], station_obs[:, :, -2:]), axis=1)
        ds = data['dS'][ix]
        directions = np.degrees(np.arctan2(ds[:, :, 0], ds[:, :, 1])) % 360
        directions = np.where(data['dS_mask'][ix] > 0, directions, np.nan)
    return (
        (pair[:, :, 1] - pair[:, :, 0]) * slope_vector(calibration['rules']),
        directions,
        station_geometry(stations),
    )


def hot_observations(folder, hours, meta, calibration):
    stations = read_json(
        ROOT / 'output/hill_of_towie_e1/l0b_r2/qualified_stations.json',
        '5909e1436559dd4334649c41c66881853ace75bc68a80f4fc9bfb30fcc60a979',
    )['stations']
    points = np.array(calibration['points'])
    if not np.array_equal(points[1:], [[s['latitude'], s['longitude']] for s in stations]):
        raise ValueError('HoT point order differs from station table')
    path = verify(folder / 'nwp_hourly.npz', meta['artifacts']['nwp_hourly.npz'])
    with np.load(path, allow_pickle=False) as data:
        axis = data['hours']
        before, after = indices(axis, hours - 2 * HOUR), indices(axis, hours - HOUR)
        obs, mask = data['calibrated'], data['calibrated_mask']
        delta = np.where((mask[before] > 0) & (mask[after] > 0), obs[after] - obs[before], np.nan)
        directions = data['directions'][after]
    return delta * slope_vector(calibration['rules']), directions, station_geometry(stations)


def decisions_for(farm, hours, logs, config):
    if farm == 'HoT':
        folder = logs / 'G2/hot_dev_f58f2ce_r5/prepared'
        meta = read_json(
            ROOT / 'output/g2/hot_dev/results82/completed.json',
            '4405feb354881edcedd3b85b98224473cbf9aa1b6b8a70c84395bc6b1ab9b4c2',
        )
        cache_hashes = meta['artifacts']
    else:
        entry = config['scaler'][farm]
        meta = read_json(ROOT / entry['path'], entry['sha256'])
        folder = logs / 'G1/g1c_27312d7_r2/prepared' / farm
        cache_hashes = {
            Path(k).name: v
            for k, v in meta['inputs'].items()
            if Path(k).name in ('points_0.npz', 'points_1.npz')
        }
    calibration = read_json(folder / 'calibration.json', meta['artifacts']['calibration.json'])
    if farm == 'HoT':
        observed, direction, (distance, bearing) = hot_observations(folder, hours, meta, calibration)
    else:
        observed, direction, (distance, bearing) = g1_observations(farm, folder, hours, meta, calibration)
    with ExitStack() as stack:
        caches = [
            stack.enter_context(np.load(verify(folder / name, cache_hashes[name]), allow_pickle=False))
            for name in ('points_0.npz', 'points_1.npz')
        ]
        cycles, forecast, target_ok = cached_forecasts(hours, caches, observed.shape[1])
    return dict(
        issue=hours, cycles=cycles, **choose(observed, direction, distance, bearing, forecast, target_ok)
    )


def score(truth, new, old, issue_ns, decisions):
    if (
        truth.shape != (len(issue_ns), 4)
        or new.shape != truth.shape
        or old.shape != truth.shape
        or not all(np.isfinite(a).all() for a in (truth, new, old))
    ):
        raise ValueError('Frozen predictions and truth must be finite and aligned')
    hourly = issue_ns.astype('datetime64[ns]').astype('datetime64[h]')
    row = indices(decisions['issue'], hourly)
    supported = decisions['target_ok'][row]
    predictions = (
        new,
        np.where(decisions['farm_old'][row], old, new),
        np.where(decisions['station_old'][row], old, new),
        np.where(supported, (new + old) / 2, new),
    )
    errors = np.stack([np.abs(p - truth) for p in predictions], axis=-1)
    mae = dict(zip(METHODS, errors.mean(axis=(0, 1)).tolist()))
    common = dict(zip(METHODS, errors[supported].mean(axis=0).tolist())) if supported.any() else None
    days = hourly.astype('datetime64[D]').astype(int)
    day = days - days.min()
    n = int(day.max()) + 1
    totals = np.zeros((n, 3))
    np.add.at(totals[:, :2], day, errors[:, :, :2].sum(axis=1) - errors[:, :, 2].sum(axis=1)[:, None])
    totals[:, 2] = np.bincount(day, minlength=n) * 4
    rng = np.random.default_rng(2024)
    starts = rng.integers(n, size=(2000, (n + 6) // 7))
    draws = ((starts[:, :, None] + np.arange(7)) % n).reshape(2000, -1)[:, :n]
    sampled = totals[draws].sum(axis=1)
    if (sampled[:, 2] == 0).any() or mae['latest'] <= 0:
        raise ValueError('Undefined paired uncertainty or relative gain')
    ci = np.percentile(sampled[:, :2] / sampled[:, 2, None], [2.5, 97.5], axis=0)
    gains = {m: mae[m] - mae['station'] for m in ('latest', 'farm')}
    percent = 100 * gains['latest'] / mae['latest']
    reasons, counts = np.unique(decisions['fallback'], return_counts=True)
    return dict(
        origins=len(decisions['issue']),
        windows=len(day),
        mae_kw=mae,
        common_target_cells=int(supported.sum()),
        common_target_mae_kw=common,
        gain_kw=gains,
        gain_vs_latest_pct=percent,
        ci95_gain_kw=dict(zip(('latest', 'farm'), ci.T.tolist())),
        station_old_fraction_origin_horizon=float(decisions['station_old'].mean()),
        farm_old_fraction_origin_horizon=float(decisions['farm_old'].mean()),
        fallback_fraction_origin_horizon={
            str(r): int(c) / decisions['fallback'].size for r, c in zip(reasons, counts)
        },
        passes=bool(percent >= 1 and np.all(ci[0] > 0)),
    )


def read_forecast_inputs(logs, config):
    refs = config['references']
    x5 = logs / refs['x5']['server_dir']
    completed = read_json(x5 / 'completed.json', refs['x5']['completed_sha256'])
    if completed['status'] != 'COMPLETED':
        raise ValueError('X5 run is incomplete')
    registry = read_json(x5 / 'X5/registry.json', completed['registry_sha256'])
    inputs = {}
    for farm in FARMS:
        cohorts = refs['x2_cohorts']
        expected = read_json(ROOT / cohorts['dir'] / f'{farm}_cohorts.json', cohorts['sha256'][farm])[
            'keys'
        ]['V2']
        keys = logs / refs['x2_a']['server_dir'] / 'A/keys' / f'{farm}_V2.npz'
        with np.load(keys, allow_pickle=False) as pack:
            issue_ns = pack['issue']
            if (
                key_hash(issue_ns) != expected['issue']
                or key_hash(pack['turbines']) != expected['turbines']
            ):
                raise ValueError(f'{farm}: development keys changed')
        if np.any(issue_ns % NS_HOUR):
            raise ValueError(f'{farm}: forecast origin off hourly grid')
        hours = np.unique(issue_ns).astype('datetime64[ns]').astype('datetime64[h]')
        lo, hi = np.array(config['splits'][farm]['V2'], dtype='datetime64[h]')
        if not len(hours) or hours[0] < lo or hours[-1] + 4 * HOUR > hi:
            raise ValueError(f'{farm}: origin or target outside development segment')
        predictions = []
        for delay in (6, 12):
            key = f'X5/{farm}/LUG_mix@{delay}/V2.npy'
            path = verify(x5 / key, registry[key])
            pred = np.load(path, allow_pickle=False)
            if pred.shape != (len(issue_ns), 4) or not np.isfinite(pred).all():
                raise ValueError(f'{farm}: invalid frozen predictions')
            predictions.append(pred.astype(float))
        inputs[farm] = (keys, expected, issue_ns, hours, predictions)
    return inputs


def run(logs):
    if not logs.is_dir():
        raise ValueError(f'Logs root does not exist: {logs}')
    protocol = verify(ROOT / PROTOCOL, PROTOCOL_SHA)
    config = read_json(
        ROOT / 'configs/i0_protocol.json',
        'b08cf8b3b51117db43ad5f986021724d1b5aa596e8113559602f02f212a94d6e',
    )
    out = logs / 'forecast_cycle_selection/v1'
    out.mkdir(parents=True, exist_ok=False)
    try:
        save(
            out / 'launch.json',
            dict(
                protocol_sha256=digest(protocol),
                script_sha256=digest(Path(__file__)),
                scope='X5 V2 only',
                station_availability='archive assumption: 1 h lag',
            ),
        )
        inputs = read_forecast_inputs(logs, config)
        frozen = {}
        for farm, (_, _, _, hours, _) in inputs.items():
            decision = decisions_for(farm, hours, logs, config)
            path = out / f'{farm}_choices.npz'
            np.savez_compressed(path, **decision)
            frozen[farm] = digest(path)
        save(out / 'selection_freeze.json', frozen)
        # All three decision files are saved before the first power-label member is read.
        labels = {}
        for farm, (keys, expected, issue_ns, _, _) in inputs.items():
            with np.load(keys, allow_pickle=False) as pack:
                truth = pack['truth']
                if (
                    key_hash(truth) != expected['truth']
                    or key_hash(pack['issue']) != expected['issue']
                    or key_hash(pack['turbines']) != expected['turbines']
                    or truth.shape != (len(issue_ns), 4)
                    or not np.isfinite(truth).all()
                ):
                    raise ValueError(f'{farm}: evaluation key/truth identity differs')
                labels[farm] = truth.astype(float)
        results = {}
        for farm, (_, _, issue_ns, _, predictions) in inputs.items():
            with np.load(verify(out / f'{farm}_choices.npz', frozen[farm]), allow_pickle=False) as choices:
                results[farm] = score(labels[farm], *predictions, issue_ns, dict(choices))
        passed = all(results[f]['passes'] for f in ('Kelmarsh', 'Penmanshiel'))
        save(out / 'results.json', dict(scope='exploratory V2', farms=results, continue_line=passed))
        save(
            out / 'completed.json',
            dict(
                status='COMPLETED',
                results_sha256=digest(out / 'results.json'),
                selection_sha256=digest(out / 'selection_freeze.json'),
            ),
        )
    except Exception as exc:
        save(out / 'failed.json', dict(error=type(exc).__name__, message=str(exc)))
        raise
    print(f'COMPLETED {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, required=True, help='Existing server outputs/logs directory')
    run(parser.parse_args().logs.resolve())
