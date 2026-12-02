"""Three-arm, paired-seed confirmation on the G1K development cohorts."""
import argparse
import multiprocessing
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_g1k as g
from scripts import i0_probe as i0, run_wjb as wjb, run_x1 as x1, run_x2 as x2

PROTOCOL = ROOT / 'configs/g1k_confirm_protocol.json'
EVAL = ('V1', 'V2')
PAIRS = (('sector', 'B0'), ('B_vec', 'B0'), ('sector', 'B_vec'))


def angle_changes(vec):
    if vec.ndim != 2 or vec.shape[1] != 18:
        raise ValueError('Expected the 18 G1K direction columns')
    return dict(i0_change=vec[:, 10:14], gfs_change=vec[:, 14:18])


def comparison(candidate, reference, issue, statistics):
    """One comparison of seed-mean losses; groups retain every turbine at an issue."""
    from utils.kelmarsh_backbone_information import paired_loss_statistics

    count = len(np.unique(issue))
    gain = float((reference - candidate).mean()) if len(issue) else None
    baseline = float(reference.mean()) if len(issue) else None
    result = dict(gain_kw=gain, relative_gain=gain / baseline if baseline else None,
                  ci95_low=None, ci95_high=None)
    if count < 3:
        result['interval_unavailable'] = 'Fewer than three distinct issue times for paired_loss_statistics'
    else:
        paired = paired_loss_statistics(candidate, reference, issue, **statistics)
        result.update(ci95_low=paired['ci95_low'], ci95_high=paired['ci95_high'])
    return result


def comparisons(loss, issue, statistics):
    return {f'{cand}_vs_{ref}': comparison(loss[cand], loss[ref], issue, statistics)
            for cand, ref in PAIRS}


def primary_criteria(main, seed_gains, minimum):
    return dict(relative_gain=main['relative_gain'] >= minimum, positive_ci=main['ci95_low'] > 0,
                all_seeds_positive=all(value > 0 for value in seed_gains))


def assess(pred, truth, issue, changes, cfg, threshold):
    issue = np.asarray(issue).astype('datetime64[ns]')
    if truth.shape != (len(issue), 4) or not np.isfinite(truth).all():
        raise ValueError('Expected aligned, finite four-horizon labels')
    avg, maes = {}, {}
    for arm in cfg['arms']:
        if set(pred[arm]) != set(cfg['seeds']):
            raise ValueError(f'{arm}: incomplete paired seeds')
        losses = []
        maes[arm] = {}
        for seed in cfg['seeds']:
            values = pred[arm][seed]
            if values.shape != truth.shape or not np.isfinite(values).all():
                raise ValueError(f'{arm}/{seed}: invalid predictions')
            loss = np.abs(values.astype(np.float64) - truth)
            losses.append(loss)
            maes[arm][seed] = float(loss.mean())
        avg[arm] = np.mean(losses, axis=0)

    stats = cfg['statistics']
    full = comparisons(avg, issue, stats)
    for cand, ref in PAIRS:
        seed_rows = {}
        for seed in cfg['seeds']:
            baseline = maes[ref][seed]
            gain = baseline - maes[cand][seed]
            seed_rows[seed] = dict(gain_kw=gain, relative_gain=gain / baseline if baseline else None)
        full[f'{cand}_vs_{ref}']['seeds'] = seed_rows

    by_h = {}
    for j in range(4):
        horizon = {arm: matrix[:, j] for arm, matrix in avg.items()}
        row = dict(all=comparisons(horizon, issue, stats))
        for name, angles in changes.items():
            column = angles[:, j]
            valid = np.isfinite(column)
            mask = valid & (np.abs(column) >= threshold)
            selected = {arm: values[mask] for arm, values in horizon.items()}
            row[name] = dict(valid_points=int(valid.sum()), selected_points=int(mask.sum()),
                             issues=len(np.unique(issue[mask])),
                             comparisons=comparisons(selected, issue[mask], stats))
        by_h[j+1] = row
    main = full['sector_vs_B0']
    criteria = None
    if main['relative_gain'] is not None and main['ci95_low'] is not None:
        criteria = primary_criteria(main, [r['gain_kw'] for r in main['seeds'].values()],
                                    cfg['minimum_relative_gain'])
    return dict(mae_kw=maes, seed_mean_mae_kw={a: v.mean() for a, v in avg.items()},
                seed_range_kw={a: max(v.values()) - min(v.values()) for a, v in maes.items()},
                full=full, by_h=by_h, primary_criteria=criteria)


def reference_check(pred, reference, truth, label, tolerance):
    result = {}
    for split in EVAL:
        actual, old, y = pred[split], reference[split], truth[split]
        if actual.shape != y.shape or old.shape != y.shape or not np.isfinite(old).all():
            raise ValueError(f'{label}/{split}: invalid reference alignment')
        mae = float(np.abs(actual - y).mean())
        ref_mae = float(np.abs(old - y).mean())
        result[split] = dict(mae_kw=mae, reference_mae_kw=ref_mae,
                             max_abs_difference_kw=float(np.abs(actual-old).max()))
        if split == 'V2' and abs(mae - ref_mae) > tolerance * ref_mae:
            raise ValueError(f'{label}: V2 MAE difference exceeds {tolerance:.1%}: {result}')
    return result


def load_inputs(args, cfg, feature_cfg):
    def checked_json(path, sha):
        return x1.read(i0.checked(path, sha))

    p = checked_json(i0.PROTOCOL, feature_cfg['i0_protocol_sha256'])
    x1p = checked_json(ROOT / 'configs/x1_protocol.json', feature_cfg['x1_protocol_sha256'])
    pin = p['pins']['receipt']
    receipt = checked_json(ROOT / pin['path'], pin['sha256'])
    uv = args.logs / feature_cfg['uv_root']
    uv_run = dict(root=uv, registry=checked_json(uv/'registry.json', feature_cfg['uv_registry_sha256']))
    x2pin = p['references']['x2_a']
    x2root = args.logs / x2pin['server_dir']
    i0.checked(x2root/'A/completed.json', x2pin['completed_sha256'])
    i0.checked(x2root/'A/registry.json', feature_cfg['x2_registry_sha256'])
    previous = args.logs / cfg['g1k_train_dir']
    done = checked_json(previous/'completed.json', cfg['g1k_completed_sha256'])
    grids = checked_json(previous/'results.json', done['results_sha256'])['farms']
    registry = checked_json(previous/'registry.json', done['registry_sha256'])
    return p, x1p, receipt, uv_run, x2.Saved(x2root, 'A'), grids, registry


def fit_farm(args, cfg, feature_cfg, inputs, farm, spec, store):
    import lightgbm as lgb

    p, x1p, receipt, uv_run, x2ref, previous, registry = inputs
    packs, cohort, _ = wjb.load_dev(args, farm, spec, p, dict(smoke=False))
    g1k_ref = {arm: {} for arm in cfg['arms']}
    for split in EVAL:
        keys = x2.key_bytes(packs[split])
        if keys != x2.key_bytes(x2ref.keys(farm, split)):
            raise ValueError(f'{farm}/{split}: X2 keys or labels differ')
        if args.mode == 'train':
            rel = f'{farm}/{split}.npz'
            with np.load(i0.checked(args.logs/cfg['g1k_train_dir']/rel, registry[rel])) as archive:
                if keys != x2.key_bytes(archive):
                    raise ValueError(f'{rel}: G1K keys or labels differ')
                for arm in cfg['arms']:
                    g1k_ref[arm][split] = archive[arm]
    if args.mode == 'smoke':
        packs, _ = i0.smoke_subset(dict(p, smoke=feature_cfg['smoke']), farm, packs, {}, x2)
    static = i0.static_table(args.data_root, farm, p)
    base, extra, audit = g.prepare_features(args, feature_cfg, p, farm, packs, static, spec['rated'],
                                            i0.load_uv(uv_run, farm), i0.load_scaler(args, farm, p), receipt)
    for pack in packs.values():
        pack.pop('x50')
    truth = {s: packs[s]['truth'] for s in EVAL}
    predictions = {s: {arm: {} for arm in cfg['arms']} for s in EVAL}
    selected, identity_checks = {}, {}
    for arm in cfg['arms']:
        grid = previous[farm]['grids'][arm]
        cell = grid['grid'][grid['selected']]
        params = dict(x1p['lightgbm'], num_leaves=[cell['leaves']], min_child_samples=[cell['child']])
        selected[arm] = {}
        for seed in cfg['seeds']:
            print(f'{farm}/{arm}/{seed}: fitting four horizons', flush=True)
            seeded = dict(feature_cfg, fit=dict(feature_cfg['fit'], seed=seed))
            pred, fit = g.fit_arm(lgb, arm, base, extra, packs, seeded, params, args.mode)
            selected[arm][seed] = fit['grid'][0]
            for split in EVAL:
                predictions[split][arm][seed] = pred[split]
            if args.mode == 'train':
                refs = {}
                if seed == feature_cfg['fit']['seed']:
                    refs['G1K'] = g1k_ref[arm]
                if arm == 'B0':
                    refs['X2_LUG'] = {s: x2ref.preds(farm, 'LUG', s, seeds=[str(seed)])[0] for s in EVAL}
                for source, ref in refs.items():
                    label = f'{farm}/{arm}/{seed}/{source}'
                    identity_checks[label] = reference_check(pred, ref, truth, label,
                                                             cfg['maximum_reference_mae_difference'])
    for split in EVAL:
        arrays = {f'{arm}_{seed}': pred for arm, rows in predictions[split].items() for seed, pred in rows.items()}
        store.put(f'{farm}/{split}.npz', issue=packs[split]['issue'], turbines=packs[split]['turbines'],
                  truth=truth[split], horizons=i0.HORIZONS, seeds=cfg['seeds'], arms=cfg['arms'],
                  **angle_changes(extra[split]['B_vec']), **arrays)
    scores = assess(predictions['V2'], truth['V2'], packs['V2']['issue'], angle_changes(extra['V2']['B_vec']),
                    cfg, feature_cfg['direction']['change_deg'])
    scores.update(fits=selected, references=identity_checks, full_cohort=cohort, feature_audit=audit,
                  x2_lug_seed_range_kw=previous[farm]['baseline_seed_range_kw'])
    return scores


def run_phase(args, cfg, out):
    start = time.monotonic()
    try:
        feature_cfg = x1.read(i0.checked(g.PROTOCOL, cfg['g1k_protocol_sha256']))
        store = i0.Store(out)
        farms = {}
        with wjb.dev_only():
            guard = wjb.guard_controls()
            inputs = load_inputs(args, cfg, feature_cfg)
            for farm, spec in x2.farms(inputs[1]).items():
                farms[farm] = fit_farm(args, cfg, feature_cfg, inputs, farm, spec, store)
                i0.save(out/farm/'results.json', farms[farm])
        result = dict(farms=farms, guard=guard, minutes=(time.monotonic()-start)/60)
        if args.mode == 'train':
            gates = [farms[f]['primary_criteria'] for f in feature_cfg['decision_farms']]
            result['decision'] = '不可估' if None in gates else (
                '开发段多种子确认通过' if all(all(gate.values()) for gate in gates) else '开发段多种子确认未通过')
        i0.save(out/'results.json', result)
        i0.save(out/'registry.json', store.registry)
    except Exception as exc:
        i0.fail(out, exc)
        raise


def require_smoke(base, identity):
    folder = base/'smoke'
    done = x1.read(folder/'completed.json')
    if done['status'] != 'COMPLETED' or done['identity'] != identity or (folder/'failed.json').exists():
        raise ValueError('Training requires a successful smoke of this commit, script and protocol')
    i0.checked(folder/'results.json', done['results_sha256'])
    i0.checked(folder/'registry.json', done['registry_sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['smoke', 'train'])
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    args = parser.parse_args()
    args.logs = args.data_root/'outputs/logs'
    cfg = x1.read(PROTOCOL)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    identity = dict(commit=commit, script_sha256=i0.digest(__file__), protocol_sha256=i0.digest(PROTOCOL))
    if args.mode == 'train':
        require_smoke(args.base, identity)
    out = args.base/args.mode
    out.mkdir(parents=True, exist_ok=False)
    i0.save(out/'launch.json', dict(identity, mode=args.mode))
    # Supervise native LightGBM fits as well as Python work. Only the parent can publish completion.
    worker = multiprocessing.get_context('spawn').Process(target=run_phase, args=(args, cfg, out))
    worker.start()
    try:
        worker.join(60 * cfg['minutes'][args.mode])
        if worker.is_alive():
            raise i0.OverBudget('超预算未完成')
        if worker.exitcode:
            raise RuntimeError(f'{args.mode} failed (exit {worker.exitcode}), see {out}')
        i0.save(out/'completed.json', dict(status='COMPLETED', identity=identity,
                                          results_sha256=i0.digest(out/'results.json'),
                                          registry_sha256=i0.digest(out/'registry.json')))
    except BaseException as exc:
        if worker.is_alive():
            worker.kill()
            worker.join()
        if not (out/'failed.json').exists():
            i0.fail(out, exc)
        raise


if __name__ == '__main__':
    main()
