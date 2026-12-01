"""Development-only G1K five-arm LightGBM experiment."""
import argparse
import csv
import io
import itertools
import re
import signal
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import i0_probe as i0, run_wjb as wjb, run_x1 as x1, run_x2 as x2

PROTOCOL = ROOT / 'configs/g1k_protocol.json'
SPLITS = ('train', 'V1', 'V2')
ARMS = ('B0', 'B_vec', 'sector', 'geometry', 'rot90')


def archive_ticks(task):
    path, member, unit = task
    with zipfile.ZipFile(path) as archive, archive.open(member) as raw:
        stream = io.TextIOWrapper(raw, encoding='utf-8-sig')
        header = next(line for line in stream if line.startswith('# Date and time,'))
        names = next(csv.reader([header[2:]]))
        cols = ['Date and time', 'Nacelle position (°)', 'Power (kW)']
        frame = pd.read_csv(stream, names=names, usecols=cols)
    frame = frame.rename(columns=dict(zip(cols, ('time', 'angle', 'power'))))
    frame['time'] = pd.to_datetime(frame.time, utc=True)
    return unit, frame


def aggregate_ticks(parts):
    """Right-labelled UTC hours; the registered six finite ten-minute ticks per variable."""
    ticks = pd.concat(parts, ignore_index=True).drop_duplicates().sort_values('time')
    dup = ticks.time.duplicated(keep=False)
    if dup.any():
        from scripts.prepare_kelmarsh_multiyear_v31 import canonical_ticks
        unique, _ = canonical_ticks([ticks[dup].rename(columns={'time': 'timestamp'})])
        ticks = pd.concat([ticks[~dup], unique.rename(columns={'timestamp': 'time'})]).sort_values('time')
    if ((ticks.time.dt.minute % 10 != 0) | (ticks.time.dt.second != 0)).any():
        raise ValueError('Off-grid SCADA ticks')
    a = np.deg2rad(ticks.angle)
    ticks = ticks.assign(sin=np.sin(a), cos=np.cos(a))
    group = ticks.groupby(ticks.time.dt.floor('h') + pd.Timedelta(hours=1))
    means = group[['sin', 'cos', 'power']].mean()
    counts = group[['angle', 'power']].count()
    angle = np.rad2deg(np.arctan2(means.sin, means.cos)) % 360
    return pd.DataFrame({'angle': angle.where((counts.angle == 6) & (np.hypot(means.sin, means.cos) >= 1e-12)),
                         'power': means.power.where(counts.power == 6)})


def hourly_source(args, farm, static, receipt, start, last):
    row = next(r for r in receipt if r['item'] == 3 and r['farm'] == farm)
    hours = np.arange(start, last + 1)
    axis = pd.to_datetime(hours, unit='h', utc=True)
    if farm == 'HoT':
        path = Path(args.logs) / 'G2/hot_dev_f58f2ce_r5/prepared/hourly_scada.csv'
        cols = ['turbine_id', 'timestamp_hour_end_utc', 'nacelle_position_deg', 'power_kw']
        frame = pd.read_csv(i0.checked(path, row['sha256']['prepared_hourly_scada.csv']), usecols=cols)
        frame = frame.rename(columns={'nacelle_position_deg': 'angle', 'power_kw': 'power'})
        frame['time'] = pd.to_datetime(frame.timestamp_hour_end_utc, utc=True)
        frames = {int(str(k).lstrip('T')): g.set_index('time') for k, g in frame.groupby('turbine_id')}
    else:
        rawdir = Path(args.data_root) / Path(static['path']).parent
        tasks = []
        for key, sha in row['sha256'].items():
            if farm == 'Kelmarsh':
                year = int(key)
                pattern = f'Kelmarsh_SCADA_{year}_*.zip'
            else:
                year = int(re.fullmatch(r'Penmanshiel_SCADA_(\d{4})_WT.*\.zip', key).group(1))
                pattern = key
            first_tick_year = (axis[0] - pd.Timedelta(hours=1)).year
            if not first_tick_year <= year <= axis[-1].year:
                continue
            paths = list(rawdir.glob(pattern))
            if len(paths) != 1:
                raise ValueError(f'Expected one registered {pattern} in {rawdir}')
            path = i0.checked(paths[0], sha)
            with zipfile.ZipFile(path) as z:
                for member in z.namelist():
                    match = re.match(rf'Turbine_Data_{farm}_(\d+)_', Path(member).name)
                    if match:
                        tasks.append((path, member, int(match[1])))
        by_unit = {}
        with ThreadPoolExecutor(max_workers=6) as pool:
            for unit, ticks in pool.map(archive_ticks, tasks):
                by_unit.setdefault(unit, []).append(ticks)
        frames = {u: aggregate_ticks(v) for u, v in by_unit.items()}
    if set(frames) != set(static['number']):
        raise ValueError(f'{farm}: hourly and static turbine identities differ')
    aligned = [frames[int(u)].reindex(axis) for u in static['number']]
    return hours, np.column_stack([g.angle for g in aligned]), np.column_stack([g.power for g in aligned])


def prefix(values):
    return np.concatenate([np.zeros_like(values[:1]), np.cumsum(values, axis=0)])


def sector_number(angles, count):
    return np.where(np.isfinite(angles), np.floor((angles % 360) / (360 / count)), -1).astype(int)


def causal_tables(hours, angle, power, g0, fit_start, fit_end, rated, cfg):
    """Row k sees prior train hours. Evaluation at the train-end boundary sees the frozen table."""
    if not np.array_equal(hours, np.arange(hours[0], hours[-1] + 1)):
        raise ValueError('Non-contiguous hourly axis')
    fit = (hours > fit_start) & (hours <= fit_end)
    pair = fit[:, None] & np.isfinite(angle) & np.isfinite(g0[:, None])
    radians = np.deg2rad(np.where(pair, angle - g0[:, None], 0.))
    sums = prefix(np.where(pair, np.sin(radians), 0.))
    cos = prefix(np.where(pair, np.cos(radians), 0.))
    offsets = np.where(prefix(pair.astype(int)) > 0, np.rad2deg(np.arctan2(sums, cos)), np.nan)
    prior = np.arange(len(hours))
    snapshot = prior + (hours >= fit_end)
    fraction = cfg['direction']['min_fraction']
    historic = i0.farm_direction(angle - offsets[prior], fraction, angle.shape[1])
    obs = i0.farm_direction(angle - offsets[snapshot], fraction, angle.shape[1])
    n = np.isfinite(power).sum(1)
    mean = np.nansum(power, axis=1) / np.maximum(n, 1)
    low, high = cfg['sector']['power_fraction']
    ok = fit & np.isfinite(historic) & (n >= fraction * power.shape[1]) & (mean >= low*rated) & (mean <= high*rated)
    ratios = np.where(ok[:, None], power / np.where(ok, mean, 1.)[:, None], np.nan)
    count = cfg['sector']['count']
    bins = sector_number(historic, count)
    valid = np.isfinite(ratios)
    def totals(mask):
        return prefix(np.where(mask, ratios, 0.))[snapshot], prefix(mask.astype(int))[snapshot]
    total, num = totals(valid)
    fallback = total / np.where(num > 0, num, np.nan)
    table = np.empty((*angle.shape, count), dtype=np.float32)
    for s in range(count):
        total, num = totals(valid & (bins == s)[:, None])
        table[:, :, s] = np.where(num >= cfg['sector']['minimum_hours'], total / np.maximum(num, 1), fallback)
    return obs, table


def nine(values):
    return np.column_stack([values, values[:, 1:] - values[:, :1]])


def new_columns(issue, observed_hours, obs, gfs, ti, table, geos, width):
    if not np.array_equal(issue, observed_hours):
        raise ValueError('Observed direction must have the issue-hour timestamp')
    observed = obs[:, None]
    g = gfs[:, 1:]
    vec = np.column_stack([np.sin(np.deg2rad(observed)), np.cos(np.deg2rad(observed)),
                           np.sin(np.deg2rad(g)), np.cos(np.deg2rad(g)),
                           i0.wrap180(g-observed), i0.wrap180(g-gfs[:, :1])])
    directions = np.column_stack([observed, g])
    indices = sector_number(directions, table.shape[1])
    values = np.take_along_axis(table, indices.clip(min=0), axis=1)
    sector = nine(np.where(indices >= 0, values, np.nan))
    geom = {name: nine(i0.exposure(ti, directions, b, w, width)) for name, b, w in geos}
    return dict(B_vec=vec, sector=sector, geometry=geom['true'], rot90=geom['rot90'])


def arm_input(base, extra, arm):
    if arm == 'B0':
        return base
    cols = [extra['B_vec']]
    if arm != 'B_vec':
        cols.append(extra['sector'])
    if arm in ('geometry', 'rot90'):
        cols.append(extra[arm])
    return np.column_stack([base[:, :-1], *cols, base[:, -1]]).astype(np.float32)


def bind_obs(pack, rows, ti, angle, power, scaler):
    x = pack['x50'][:, -1]
    ref = x[:, [2, 3, 49]].astype(float) * scaler['scale'][[2, 3, -1]] + scaler['mean'][[2, 3, -1]]
    a = np.deg2rad(angle[rows, ti])
    actual = np.column_stack([np.sin(a), np.cos(a), power[rows, ti]])
    error = np.abs(actual - ref).max(axis=0)
    if not np.all(error <= [1e-4, 1e-4, 0.001]):
        raise ValueError(f'Hourly SCADA differs from x50 sin/cos/kW: {error}')
    return error.tolist()


def prepare_features(args, cfg, p, farm, packs, static, rated, uv, scaler, receipt):
    end = i0.hour_stamp(p['splits'][farm]['V1'][0])
    times = {s: i0.hours_of(pack['issue']) for s, pack in packs.items()}
    if times['train'].max() >= end or min(times[s].min() for s in ('V1', 'V2')) < end:
        raise ValueError('Training and evaluation timestamps overlap')
    start = i0.hour_stamp(cfg['train_start'][farm])
    if args.mode == 'smoke':
        start = end - cfg['smoke']['train_days'] * 24
    hours, angle, power = hourly_source(args, farm, static, receipt, start, times['V2'].max())
    delay = cfg['direction']['cycle_delay_hours']
    forecast = i0.gfs_direction(uv, hours, delay, np.arange(5))
    obs, sector = causal_tables(hours, angle, power, forecast[:, 0], start, end, rated, cfg)
    geos = i0.geometries(static, p['I0B'], 0)
    base, extra, audit = {}, {}, {}
    for s, pack in packs.items():
        ih = times[s]
        row = ih - start
        ti = i0.static_index(static['ids'], pack['turbines'])
        binding = i0.bind_block(pack['x50'][:, -1, 20:49], ih, uv, scaler['nwp_mean'], scaler['nwp_scale'],
                                delay, cfg['direction']['binding_tolerance'])
        if row.min() < 0 or row.max() >= len(hours):
            raise ValueError('Window outside the hourly observation source')
        error = bind_obs(pack, row, ti, angle, power, scaler)
        base[s] = x2.tree_matrix(pack, 'LUG', farm == 'HoT')
        if args.mode == 'smoke' and not np.array_equal(base[s], x1.tree_features(pack, farm == 'HoT')):
            raise ValueError('Frozen X1/X2 LUG inputs differ')
        extra[s] = new_columns(ih, hours[row], obs[row], forecast[row], ti, sector[row, ti],
                               geos, cfg['geometry']['half_width_deg'])
        audit[s] = dict(rows=len(ih), issues=len(np.unique(ih)), gfs_binding=binding,
                        max_hourly_error_sin_cos_kw=error, columns={
                            arm: dict(count=v.shape[1], finite_per_column=np.isfinite(v).sum(0).tolist())
                            for arm, v in extra[s].items()})
    return base, extra, audit


def fit_arm(lgb, arm, base, extra, packs, cfg, params, mode):
    X = {s: arm_input(base[s], extra[s], arm) for s in SPLITS}
    grid = list(itertools.product(params['num_leaves'], params['min_child_samples']))
    best, rows = None, []
    budget = cfg['smoke' if mode == 'smoke' else 'formal']
    for leaves, child in grid[:budget['grid_cells']]:
        fit = x2.lgb_params(params, leaves, child, cfg['fit']['seed'], cfg['fit']['threads'], {})
        models = x2.fit_horizons(lgb, X['train'], packs['train']['truth'], X['V1'], packs['V1']['truth'],
                                 fit, params['early_stopping_rounds'])
        pv = np.column_stack([m.predict(X['V1']) for m in models])
        mae = np.abs(pv - packs['V1']['truth']).mean()
        rows.append(dict(leaves=leaves, child=child, v1_mae=float(mae),
                         best_iterations=[m.best_iteration_ for m in models]))
        if best is None or mae < best[0]:
            best = mae, models, pv, len(rows)-1
    _, models, pv, selected = best
    pred = dict(V1=pv, V2=np.column_stack([m.predict(X['V2']) for m in models]))
    if not all(np.isfinite(a).all() for a in pred.values()):
        raise ValueError('Nonfinite predictions')
    return pred, dict(grid=rows, selected=selected)


def choose_arms(mae1, mae2):
    return min(ARMS[:3], key=mae2.get), min(('B_vec', 'sector'), key=mae1.get)


def decision(farms, cfg):
    rows = [farms[f] for f in cfg['decision_farms']]
    if any(r.get('status') != 'completed' for r in rows):
        return '不可估'
    if all(r['passes']['geometry'] for r in rows) and not any(r['passes']['veto'] for r in rows):
        return '几何晋级'
    return '方向晋级' if all(r['passes']['direction'] for r in rows) else '未满足两场联合晋级条件'


def assess(pred, packs, extra, delta, cfg):
    v2 = packs['V2']
    truth = v2['truth']
    mae = {s: {a: float(np.abs(v[s] - packs[s]['truth']).mean()) for a, v in pred.items()} for s in ('V1', 'V2')}
    ref, direction = choose_arms(mae['V1'], mae['V2'])
    pairs = dict(geometry_ref=('geometry', ref), geometry_rot=('geometry', 'rot90'),
                 veto=('rot90', 'sector'), direction=(direction, 'B0'), vector=('B_vec', 'B0'),
                 sector=('sector', 'B_vec'))
    stats = {}
    for key, (a,b) in pairs.items():
        comparison = wjb.compare(cfg['statistics'], pred[a]['V2'], pred[b]['V2'], truth, v2['issue'])
        gain = comparison['gain']
        stats[key] = dict(candidate=a, reference=b, gain_kw=gain, relative=gain/mae['V2'][b],
                          ci95_low=comparison['ci95_low'], ci95_high=comparison['ci95_high'])
        point_gain = np.abs(pred[b]['V2']-truth) - np.abs(pred[a]['V2']-truth)
        stats[key]['by_h_kw'] = point_gain.mean(0).tolist()
        subsets = {'wake': np.abs(extra['geometry'][:, -4:]) >= delta,
                   'gfs_change': np.abs(extra['B_vec'][:, -4:]) >= cfg['direction']['change_deg']}
        stats[key]['subsets'] = {k: dict(n=int(mask.sum()), gain_kw=float(point_gain[mask].mean()) if mask.any() else None)
                                 for k, mask in subsets.items()}
    def passes(key):
        return stats[key]['ci95_low'] > 0 and stats[key]['relative'] >= cfg['minimum_relative_gain']
    return dict(status='completed', mae_kw=mae, strongest_non_geometry=ref, v1_choice=direction, comparisons=stats,
                passes=dict(geometry=passes('geometry_ref') and stats['geometry_rot']['ci95_low'] > 0,
                            veto=passes('veto'), direction=passes('direction')))


def farm_run(args, cfg, p, x1p, farm, spec, x2ref, uv_run, receipt, delta, out, store):
    import lightgbm as lgb
    packs, full, _ = wjb.load_dev(args, farm, spec, p, dict(smoke=False))
    baseline, seeds = {}, {}
    for s in ('V1', 'V2'):
        if x2.key_bytes(packs[s]) != x2.key_bytes(x2ref.keys(farm, s)):
            raise ValueError(f'{farm}/{s}: X2 window keys differ')
        baseline[s] = x2ref.preds(farm, 'LUG', s, seeds=['2024'])[0]
        if baseline[s].shape != packs[s]['truth'].shape:
            raise ValueError('X2 prediction shape differs')
    if args.mode == 'smoke':
        packs, baseline = i0.smoke_subset(dict(p, smoke=cfg['smoke']), farm, packs, baseline, x2)
    else:
        for seed in ('2024', '2025', '2026'):
            arr = x2ref.preds(farm, 'LUG', 'V2', seeds=[seed])[0]
            seeds[seed] = float(np.abs(arr-packs['V2']['truth']).mean())
    print(f'{farm}: constructing hourly features', flush=True)
    static = i0.static_table(args.data_root, farm, p)
    base, extra, audit = prepare_features(args, cfg, p, farm, packs, static, spec['rated'], i0.load_uv(uv_run, farm),
                                          i0.load_scaler(args, farm, p), receipt)
    # x50 is the largest allocation; all arms now use the common verified base.
    for pack in packs.values():
        pack.pop('x50')
    predictions, grids, identity = {}, {}, {}
    for arm in ARMS:
        print(f'{farm}: fitting {arm}', flush=True)
        predictions[arm], grids[arm] = fit_arm(lgb, arm, base, extra, packs, cfg, x1p['lightgbm'], args.mode)
        if arm == 'B0' and args.mode == 'train':
            truth = packs['V2']['truth']
            ref_mae = float(np.abs(baseline['V2'] - truth).mean())
            rel = abs(float(np.abs(predictions[arm]['V2'] - truth).mean())-ref_mae) / ref_mae
            identity = dict(relative_mae_difference=rel, max_abs_prediction_difference={
                s: float(np.abs(arr-baseline[s]).max()) for s, arr in predictions[arm].items()})
            if rel > cfg['maximum_b0_relative_difference']:
                raise ValueError(f'{farm}: B0 identity failed {identity}')
    for s in ('V1', 'V2'):
        store.put(f'{farm}/{s}.npz', issue=packs[s]['issue'], turbines=packs[s]['turbines'], truth=packs[s]['truth'],
                  **{arm: pred[s] for arm, pred in predictions.items()},
                  wake_delta=extra[s]['geometry'][:, -4:], gfs_change=extra[s]['B_vec'][:, -4:])
    result = assess(predictions, packs, extra['V2'], delta, cfg)
    result.update(full_cohort=full, feature_audit=audit, grids=grids, b0_identity=identity,
                  baseline_seed_maes=seeds, baseline_seed_range_kw=max(seeds.values())-min(seeds.values()) if seeds else None)
    i0.save(out / farm / 'results.json', result)
    return result


def report(farms, cfg, base):
    lines = ['# G1K 开发段结果', '', f'联合判定为 **{decision(farms, cfg)}**。HoT 只报告。', '',
             '| 场 | B0 | B_vec | 经验扇区 | 显式几何 | 旋转 90° |', '|---|---:|---:|---:|---:|---:|']
    for f,r in farms.items():
        lines.append('| ' + ' | '.join([f] + [f"{r['mae_kw']['V2'][a]:.3f}" for a in ARMS]) + ' |')
    lines += ['', '表中为 V2 全窗 MAE（kW）。配对增益正值表示候选臂误差更低。', '']
    for f,r in farms.items():
        lines += [f'## {f}', '']
        for k,c in r['comparisons'].items():
            lines.append(f"- {c['candidate']} 对 {c['reference']}（{k}）增益 {c['relative']:.2%}，"
                         f"差值 {c['gain_kw']:.3f} kW，95% CI [{c['ci95_low']:.3f}, {c['ci95_high']:.3f}] kW。")
        lines += ['', f"几何条件 {r['passes']['geometry']}，旋转否决 {r['passes']['veto']}，方向条件 {r['passes']['direction']}。", '']
    (base/'SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['smoke','train','report'])
    ap.add_argument('--data-root', required=True, type=Path)
    ap.add_argument('--base', required=True, type=Path)
    args = ap.parse_args()
    args.logs = args.data_root/'outputs/logs'
    cfg = x1.read(PROTOCOL)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    identity = dict(commit=commit, protocol_sha256=i0.digest(PROTOCOL), script_sha256=i0.digest(__file__))
    def completed(mode):
        folder = args.base/mode
        done = x1.read(folder/'completed.json')
        if done['identity'] != identity or done['status'] != 'COMPLETED' or (folder/'failed.json').exists():
            raise ValueError(f'{mode} has no matching successful receipt')
        return x1.read(i0.checked(folder/'results.json', done['results_sha256']))
    if args.mode == 'report':
        report(completed('train')['farms'], cfg, args.base)
        return
    if args.mode == 'train':
        completed('smoke')
    out = args.base/args.mode
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    def expired(*_):
        raise i0.OverBudget('超预算未完成')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(60*cfg['smoke' if args.mode=='smoke' else 'formal']['minutes'])
    try:
        i0.save(out/'launch.json', dict(identity, mode=args.mode))
        p = x1.read(i0.checked(ROOT/'configs/i0_protocol.json', cfg['i0_protocol_sha256']))
        x1p = x1.read(i0.checked(ROOT/'configs/x1_protocol.json', cfg['x1_protocol_sha256']))
        pin = p['pins']['receipt']
        receipt = x1.read(i0.checked(ROOT/pin['path'], pin['sha256']))
        uv = args.logs/cfg['uv_root']
        uv_run = dict(root=uv, registry=x1.read(i0.checked(uv/'registry.json', cfg['uv_registry_sha256'])))
        b_results = x1.read(i0.checked(uv.parent/'B/results.json', cfg['i0_b_results_sha256']))
        x2pin = p['references']['x2_a']
        x2root = args.logs/x2pin['server_dir']
        i0.checked(x2root/'A/completed.json', x2pin['completed_sha256'])
        i0.checked(x2root/'A/registry.json', cfg['x2_registry_sha256'])
        x2ref = x2.Saved(x2root, 'A')
        farms, store = {}, i0.Store(out)
        with wjb.dev_only():
            guard = wjb.guard_controls()
            for farm, spec in x2.farms(x1p).items():
                delta = b_results['farms'][farm]['wake']['gfs']['geometries']['true']['delta']
                farms[farm] = farm_run(args,cfg,p,x1p,farm,spec,x2ref,uv_run,receipt,delta,out,store)
        result = dict(farms=farms, guard=guard, minutes=(time.monotonic()-start)/60)
        if args.mode=='train':
            result['decision'] = decision(farms,cfg)
        i0.save(out/'results.json',result)
        i0.save(out/'registry.json',store.registry)
        i0.save(out/'completed.json',dict(status='COMPLETED',identity=identity,results_sha256=i0.digest(out/'results.json'),
                                         registry_sha256=i0.digest(out/'registry.json')))
    except Exception as exc:
        i0.fail(out, exc)
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    main()
