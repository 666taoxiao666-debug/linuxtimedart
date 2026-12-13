"""Last-ten-minute peer observations on G1K development windows only."""
import argparse
import csv
import io
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import i0_probe as i0, run_g1k as g, run_g1k_confirm as parent
from scripts import run_wjb as wjb, run_x2 as x2

from scripts import run_peer_power as v1

CONFIG = ROOT / "configs/peer_power_v2.json"


def archive_ticks(task):
    path, member, unit = task
    with zipfile.ZipFile(path) as archive, archive.open(member) as raw:
        stream = io.TextIOWrapper(raw, encoding='utf-8-sig')
        header = next(line for line in stream if line.startswith('# Date and time,'))
        names = next(csv.reader([header[2:]]))
        cols = ['Date and time', 'Nacelle position (°)', 'Power (kW)', 'Wind speed (m/s)']
        frame = pd.read_csv(stream, names=names, usecols=cols)
    frame = frame.rename(columns=dict(zip(cols, ('time', 'angle', 'power', 'wind'))))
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
    if ticks.time.duplicated().any() or (ticks.time != ticks.time.dt.floor("10min")).any():
        raise ValueError('Ambiguous ten-minute interval')
    # K/P are start-stamped. The sample at exactly t is not available at issue t.
    end = ticks[ticks.time.dt.minute == 50].set_index('time')[['power', 'wind']]
    end.index = end.index + pd.Timedelta(minutes=10)
    end.columns = ['p10', 'w10']
    hourly = g.aggregate_ticks([ticks[['time', 'angle', 'power']]])
    wind = ticks.groupby(ticks.time.dt.floor('h') + pd.Timedelta(hours=1)).wind
    hourly['wind'] = wind.mean().where(wind.count() == 6)
    return hourly.join(end)


def hourly_source(args, farm, static, receipt, start, last):
    row = next(r for r in receipt if r['item'] == 3 and r['farm'] == farm)
    if start > last or last >= i0.hour_stamp(row['year'].split('-')[-1] + '-12-31') + 24:
        raise ValueError('Outside the registered development years')
    hours = np.arange(start, last + 1)
    axis = pd.to_datetime(hours, unit='h', utc=True)
    if farm == 'HoT':
        path = Path(args.logs) / 'G2/hot_dev_f58f2ce_r5/prepared/hourly_scada.csv'
        cols = ['turbine_id', 'timestamp_hour_end_utc', 'nacelle_position_deg', 'power_kw',
                'wind_speed_mps', 'power_last10_kw', 'wind_last10_mps']
        frame = pd.read_csv(i0.checked(path, row['sha256']['prepared_hourly_scada.csv']), usecols=cols)
        frame = frame.rename(columns={'nacelle_position_deg': 'angle', 'power_kw': 'power',
                                      'wind_speed_mps': 'wind', 'power_last10_kw': 'p10', 'wind_last10_mps': 'w10'})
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
    return hours, {k: np.column_stack([table[k] for table in aligned])
                   for k in ('angle', 'power', 'wind', 'p10', 'w10')}


def peer_features(obs, xy, from_deg, fraction):
    """Ten issue-time features, using a single roster for all peer statistics."""
    last = np.stack([obs['p10'], obs['w10']], axis=-1).astype(float)
    hour = np.stack([obs['power'], obs['wind']], axis=-1).astype(float)
    nt, n, _ = last.shape
    if n < 2 or not 0 < fraction <= 1 or xy.shape != (n, 2) or len(from_deg) != nt:
        raise ValueError('Invalid peer geometry or clock')
    valid = np.isfinite(last).all(2) & np.isfinite(hour).all(2)
    result = np.full((nt, n, 10), np.nan, np.float32)
    bearing, _ = i0.pair_tables(xy, np.ones(n), np.inf)
    for target in range(n):
        ids = np.flatnonzero(np.arange(n) != target)
        enough = valid[:, ids].sum(1) >= fraction * (n - 1)
        if not enough.any():
            continue
        rows = np.flatnonzero(enough)
        mask = valid[rows[:, None], ids]
        end = np.where(mask[:, :, None], last[rows[:, None], ids], np.nan)
        delta = end - hour[rows[:, None], ids]
        median = np.nanmedian(end, axis=1)
        # Meteorological FROM direction, bearing measured from target to peer.
        theta = from_deg[rows, None] - bearing[target, ids]
        cosine = np.cos(np.deg2rad(theta))
        weights = np.where(mask & (cosine > 1e-8), cosine ** 2, 0.)
        total = weights.sum(axis=1, keepdims=True)
        front = np.nansum(end * weights[:, :, None], axis=1) / np.where(total > 0, total, np.nan)
        columns = np.stack([median, np.nanmedian(delta, axis=1),
                            np.nanmedian(abs(end - median[:, None]), axis=1),
                            last[rows, target] - median, front - np.nanmean(end, axis=1)], axis=2)
        result[rows, target] = columns.reshape(len(rows), 10)
    return result


def bind_ticks(pack, rows, units, obs, scaler):
    # Reconstruct the registered final tick from x50, never from a label.
    channels = [6, 7, 0]
    x = pack["x50"][:, -1, channels].astype(float)
    frozen = x * scaler["scale"][channels] + scaler["mean"][channels]
    actual = np.column_stack([obs[k][rows, units] for k in ("p10", "w10", "wind")])
    errors = np.abs(frozen - actual).max(0)
    if not np.all(errors <= [0.001, 0.0001, 0.0001]):
        raise ValueError(f"Final tick or hourly wind differs from x50: {errors}")
    return errors


def previous_arrays(args, cfg, farm, packs, seeds):
    folder = args.logs / cfg["previous"]
    done = i0.read(i0.checked(folder / "completed.json", cfg["previous_completed_sha256"]))
    if (done["status"] != "COMPLETED" or (folder / "failed.json").exists()
            or done["identity"]["commit"] != cfg["previous_commit"]):
        raise ValueError("Invalid v1 reference")
    registry = i0.read(i0.checked(folder / "registry.json", done["registry_sha256"]))
    rel = f"{farm}/V2.npz"
    with np.load(i0.checked(folder / rel, registry[rel]), allow_pickle=False) as data:
        if (x2.key_bytes(data) != x2.key_bytes(packs["V2"])
                or not np.array_equal(data["seeds"], seeds)
                or not np.array_equal(data["horizons"], i0.HORIZONS)):
            raise ValueError("Previous seed, label or window mismatch")
        return data["candidate"]


def design(args, cfg, feature, protocol, farm, rated, packs, uv_run, receipt):
    static = i0.static_table(args.data_root, farm, protocol)
    scaler = i0.load_scaler(args, farm, protocol)
    uv = i0.load_uv(uv_run, farm)
    end = i0.hour_stamp(protocol["splits"][farm]["V1"][0])
    start = i0.hour_stamp(feature["train_start"][farm])
    if args.mode == "smoke":
        start = end - feature["smoke"]["train_days"] * 24
    last = i0.hours_of(packs["V2"]["issue"]).max()
    hours, obs = hourly_source(args, farm, static, receipt, start, last)
    angle, power = obs["angle"], obs["power"]
    if not np.array_equal(hours, np.arange(start, last + 1)):
        raise ValueError("SCADA hour grid is incomplete")
    delay = feature["direction"]["cycle_delay_hours"]
    forecast = i0.gfs_direction(uv, hours, delay, np.arange(5))
    observed, sector = g.causal_tables(hours, angle, power, forecast[:, 0], start, end, rated, feature)
    peers = peer_features(obs, static["xy"], observed, cfg["minimum_peer_fraction"])
    geometry = i0.geometries(static, protocol["I0B"], 0)
    matrices, audit = {}, {}
    for name, pack in packs.items():
        issue = i0.hours_of(pack["issue"])
        rows = issue - start
        if rows.min() < 0 or rows.max() >= len(hours):
            raise ValueError(f"{farm}/{name}: invalid SCADA index")
        unit = i0.static_index(static["ids"], pack["turbines"])
        bound = i0.bind_block(pack["x50"][:, -1, 20:49], issue, uv, scaler["nwp_mean"],
                              scaler["nwp_scale"], delay, feature["direction"]["binding_tolerance"])
        errors = g.bind_obs(pack, rows, unit, angle, power, scaler)
        tick_errors = bind_ticks(pack, rows, unit, obs, scaler)
        extra = g.new_columns(issue, hours[rows], observed[rows], forecast[rows], unit,
                              sector[rows, unit], geometry, feature["geometry"]["half_width_deg"])
        base = g.arm_input(x2.tree_matrix(pack, "LUG", farm == "HoT"), extra, cfg["reference_arm"])
        added = peers[rows, unit]
        if np.isinf(added).any() or not np.isfinite(added[:, 0]).any():
            raise ValueError(f"{farm}/{name}: invalid peer coverage")
        matrices[name] = np.column_stack([base[:, :-1], added, base[:, -1]])
        audit[name] = dict(keys=x2.key_bytes(pack), gfs_binding=bound, observed_error=errors, tick_error=tick_errors,
                           rows=len(rows), peer_finite_counts=np.isfinite(added).sum(0),
                           feature_sha256=hashlib.sha256(np.ascontiguousarray(matrices[name])).hexdigest())
        pack.pop("x50")
    return matrices, audit


def fit_farm(args, farm, spec, cfg, parent_cfg, feature, inputs, registry, store):
    import lightgbm as lgb

    protocol, x1p, receipt, uv_run, _, previous, _ = inputs
    packs, cohort, _ = wjb.load_dev(args, farm, spec, protocol, dict(smoke=False))
    v1.check_split(packs, protocol["splits"][farm])
    seeds = parent_cfg["seeds"]
    refs = v1.reference_arrays(args.logs / cfg["reference"], registry, farm, packs, seeds, cfg["reference_arm"])
    prior = previous_arrays(args, cfg, farm, packs, seeds)
    smoke = args.mode == "smoke"
    if smoke:
        packs, _ = i0.smoke_subset(dict(protocol, smoke=feature["smoke"]), farm, packs, {}, x2)
        seeds = seeds[:1]
    matrix, audit = design(args, cfg, feature, protocol, farm, spec["rated"], packs, uv_run, receipt)
    grid = previous[farm]["grids"][cfg["reference_arm"]]
    selected = grid["grid"][grid["selected"]]
    fit_cfg = x1p["lightgbm"]
    budget = {"n_estimators": cfg["smoke_rounds"]} if smoke else {}
    predictions = {s: [] for s in parent.EVAL}
    fits = {}
    for seed in seeds:
        print(f"{args.mode} {farm} seed={seed} fitting h1-h4", flush=True)
        params = x2.lgb_params(fit_cfg, selected["leaves"], selected["child"], seed, feature["fit"]["threads"], budget)
        models = x2.fit_horizons(lgb, matrix["train"], packs["train"]["truth"], matrix["V1"],
                                 packs["V1"]["truth"], params, fit_cfg["early_stopping_rounds"])
        for name in parent.EVAL:
            pred = np.column_stack([model.predict(matrix[name]) for model in models])
            if pred.shape != packs[name]["truth"].shape or not np.isfinite(pred).all():
                raise ValueError("Invalid predictions")
            predictions[name].append(pred)
        model_dir = store.root / farm / str(seed)
        hashes = x2.save_boosters(models, model_dir)
        for filename, sha in hashes.items():
            store.registry[f"{farm}/{seed}/{filename}"] = sha
        fits[seed] = dict(rounds=[m.best_iteration_ for m in models], leaves=selected["leaves"],
                          min_child_samples=selected["child"])
        print(f"{args.mode} {farm} seed={seed} completed 4 fits", flush=True)
    for name in parent.EVAL:
        pack = packs[name]
        store.put(f"{farm}/{name}.npz", issue=pack["issue"], turbines=pack["turbines"], truth=pack["truth"],
                  horizons=i0.HORIZONS, seeds=seeds, candidate=np.stack(predictions[name]))
    result = dict(full_cohort=cohort, audit=audit, fits=fits)
    if not smoke:
        predicted = np.stack(predictions["V2"])
        result["V2"] = v1.score(predicted, refs["V2"], packs["V2"], spec["rated"], parent_cfg)
        result["vs_v1"] = v1.score(predicted, prior, packs["V2"], spec["rated"], parent_cfg)
    return result


def phase(args, cfg, identity):
    import lightgbm as lgb

    start = time.monotonic()
    out = args.base / args.mode
    out.mkdir(exist_ok=False)
    i0.save(out / "launch.json", dict(identity, mode=args.mode, pid=os.getpid()))
    try:
        if lgb.__version__ != cfg["lightgbm"] or cfg["development_only"] is not True:
            raise ValueError("Environment or development scope mismatch")
        parent_cfg = i0.read(i0.checked(parent.PROTOCOL, cfg["parent_protocol_sha256"]))
        feature = i0.read(i0.checked(g.PROTOCOL, parent_cfg["g1k_protocol_sha256"]))
        folder = args.logs / cfg["reference"]
        done = i0.read(i0.checked(folder / "completed.json", cfg["reference_completed_sha256"]))
        if done["status"] != "COMPLETED" or (folder / "failed.json").exists():
            raise ValueError("Reference is not complete")
        registry = i0.read(i0.checked(folder / "registry.json", done["registry_sha256"]))
        store = i0.Store(out)
        farms = {}
        with wjb.dev_only():
            guard = wjb.guard_controls()
            inputs = parent.load_inputs(args, parent_cfg, feature)
            for farm, spec in x2.farms(inputs[1]).items():
                print(f"{args.mode} preparing {farm}", flush=True)
                farms[farm] = fit_farm(args, farm, spec, cfg, parent_cfg, feature, inputs, registry, store)
                i0.save(out / farm / "results.json", farms[farm])
        results = dict(farms=farms, guard=guard, minutes=(time.monotonic() - start) / 60)
        if args.mode == "train":
            results["passed"] = all(farms[f]["V2"]["passed"] for f in feature["decision_farms"])
        for path, sha in store.registry.items():
            i0.checked(out / path, sha)
        i0.save(out / "results.json", results)
        i0.save(out / "registry.json", store.registry)
        i0.save(out / "completed.json", dict(status="COMPLETED", identity=identity,
                                             results_sha256=i0.digest(out / "results.json"),
                                             registry_sha256=i0.digest(out / "registry.json")))
        print(f"{args.mode} completed", flush=True)
    except BaseException as exc:
        i0.fail(out, exc)
        raise


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    args.logs = args.data_root / "outputs/logs"
    args.base.parent.mkdir(parents=True, exist_ok=True)
    with (args.base.parent / "peer-power-v2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.base.mkdir(exist_ok=False)
        identity = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                        script_sha256=i0.digest(__file__), protocol_sha256=i0.digest(CONFIG),
                        helpers_sha256=i0.digest(v1.__file__))
        cfg = i0.read(CONFIG)
        args.mode = "smoke"
        phase(args, cfg, identity)
        parent.require_smoke(args.base, identity)
        args.mode = "train"
        phase(args, cfg, identity)


if __name__ == "__main__":
    main()
