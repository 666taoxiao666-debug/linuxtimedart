"""Development-only comparison against the frozen G1K-confirm direction baseline."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import i0_probe as i0, run_g1k as g, run_g1k_confirm as parent
from scripts import run_wjb as wjb, run_x2 as x2

CONFIG = ROOT / "configs/peer_power_v1.json"


def peer_features(power, lags, fraction):
    """[hour, unit, feature]. Only real SCADA hours determine the peer roster."""
    power = np.asarray(power, dtype=np.float64)
    if power.ndim != 2 or power.shape[1] < 2 or not 0 < fraction <= 1:
        raise ValueError("Expected an hourly array with at least two turbines")
    possible = power.shape[1] - 1

    def excluding_self(values):
        return values.sum(axis=1, keepdims=True) - values

    def moments(values):
        present = np.isfinite(values)
        count = excluding_self(present.astype(int))
        safe = np.where(present, values, 0.0)
        denominator = np.where(count >= possible * fraction, count, np.nan)
        return safe, denominator, excluding_self(safe) / denominator, count / possible

    safe, denom, mean, coverage = moments(power)
    variance = excluding_self(safe ** 2) / denom - mean ** 2
    columns = [mean, np.sqrt(np.maximum(variance, 0)), power - mean, coverage]
    for lag in lags:
        if not isinstance(lag, int) or lag < 1:
            raise ValueError("Expected positive whole-hour lags")
        # A pair must be observed at both endpoints. Never subtract changing-roster means.
        delta = np.full_like(power, np.nan)
        delta[lag:] = power[lag:] - power[:-lag]
        safe, denom, change, paired = moments(delta)
        rising = excluding_self((safe > 0).astype(int)) / denom
        columns.extend([change, rising, paired])
    return np.stack(columns, axis=2).astype(np.float32)


def check_split(packs, bounds):
    for name, pack in packs.items():
        issue = i0.hours_of(pack["issue"])
        if not len(issue) or not np.isfinite(pack["truth"]).all():
            raise ValueError(f"{name}: empty split or invalid labels")
        expected = issue[:, None] + i0.HORIZONS
        if not np.array_equal(i0.hours_of(pack["times"]), expected):
            raise ValueError(f"{name}: target clock differs from issue + horizon")
        if name == "train":
            if (expected > i0.hour_stamp(bounds["V1"][0])).any():
                raise ValueError("Training targets extend into validation")
        elif not x2.period(pack["times"], bounds[name]).all():
            raise ValueError(f"{name}: target outside development split")


def reference_arrays(folder, registry, farm, packs, seeds, arm):
    references = {}
    for name in parent.EVAL:
        rel = f"{farm}/{name}.npz"
        with np.load(i0.checked(folder / rel, registry[rel]), allow_pickle=False) as data:
            if x2.key_bytes(data) != x2.key_bytes(packs[name]):
                raise ValueError(f"{rel}: reference keys or labels differ")
            if not np.array_equal(data["seeds"], seeds) or not np.array_equal(data["horizons"], i0.HORIZONS):
                raise ValueError(f"{rel}: seed or horizon mismatch")
            references[name] = np.stack([data[f"{arm}_{seed}"] for seed in seeds])
    return references


def design(args, cfg, feature, protocol, farm, rated, packs, uv_run, receipt):
    static = i0.static_table(args.data_root, farm, protocol)
    scaler = i0.load_scaler(args, farm, protocol)
    uv = i0.load_uv(uv_run, farm)
    end = i0.hour_stamp(protocol["splits"][farm]["V1"][0])
    start = i0.hour_stamp(feature["train_start"][farm])
    if args.mode == "smoke":
        start = end - feature["smoke"]["train_days"] * 24
    last = i0.hours_of(packs["V2"]["issue"]).max()
    hours, angle, power = g.hourly_source(args, farm, static, receipt, start, last)
    if not np.array_equal(hours, np.arange(start, last + 1)):
        raise ValueError("SCADA hour grid is incomplete")
    peers = peer_features(power, cfg["lag_hours"], cfg["minimum_peer_fraction"])
    delay = feature["direction"]["cycle_delay_hours"]
    forecast = i0.gfs_direction(uv, hours, delay, np.arange(5))
    observed, sector = g.causal_tables(hours, angle, power, forecast[:, 0], start, end, rated, feature)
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
        extra = g.new_columns(issue, hours[rows], observed[rows], forecast[rows], unit,
                              sector[rows, unit], geometry, feature["geometry"]["half_width_deg"])
        base = g.arm_input(x2.tree_matrix(pack, "LUG", farm == "HoT"), extra, cfg["reference_arm"])
        added = peers[rows, unit]
        if np.isinf(added).any() or not np.isfinite(added[:, 0]).any():
            raise ValueError(f"{farm}/{name}: invalid peer coverage")
        matrices[name] = np.column_stack([base[:, :-1], added, base[:, -1]])
        audit[name] = dict(keys=x2.key_bytes(pack), gfs_binding=bound, observed_error=errors,
                           rows=len(rows), peer_finite_counts=np.isfinite(added).sum(0),
                           feature_sha256=hashlib.sha256(np.ascontiguousarray(matrices[name])).hexdigest())
        pack.pop("x50")
    return matrices, audit


def score(candidate, reference, pack, rated, parent_cfg):
    y = pack["truth"].astype(np.float64)
    if candidate.shape != (len(parent_cfg["seeds"]), len(y), 4) or reference.shape != candidate.shape:
        raise ValueError("Unexpected seed/window/horizon dimensions")
    if not np.isfinite(candidate).all() or not np.isfinite(reference).all() or y.var() == 0:
        raise ValueError("Unscorable predictions or labels")
    cand, ref = np.abs(candidate - y), np.abs(reference - y)
    pair = parent.comparison(cand.mean(0), ref.mean(0), pack["issue"], parent_cfg["statistics"])
    gains = (ref - cand).mean(axis=(1, 2))
    gates = parent.primary_criteria(pair, gains, parent_cfg["minimum_relative_gain"])
    return dict(reference=x2.metrics(reference, y, rated)["seed_mean"],
                candidate=x2.metrics(candidate, y, rated)["seed_mean"],
                reference_by_horizon=by_horizon(reference, y), candidate_by_horizon=by_horizon(candidate, y),
                paired=pair, gains_by_seed_kw=gains, checks=gates, passed=all(gates.values()))


def by_horizon(predictions, truth):
    error = predictions - truth
    mse = (error ** 2).mean(axis=1)
    variance = truth.var(axis=0)
    if (variance <= 0).any():
        raise ValueError("Constant target at a forecast horizon")
    return dict(mae=np.abs(error).mean(axis=(0, 1)), rmse=np.sqrt(mse).mean(axis=0),
                r2=1 - mse.mean(axis=0) / variance)


def fit_farm(args, farm, spec, cfg, parent_cfg, feature, inputs, registry, store):
    import lightgbm as lgb

    protocol, x1p, receipt, uv_run, _, previous, _ = inputs
    packs, cohort, _ = wjb.load_dev(args, farm, spec, protocol, dict(smoke=False))
    check_split(packs, protocol["splits"][farm])
    seeds = parent_cfg["seeds"]
    refs = reference_arrays(args.logs / cfg["reference"], registry, farm, packs, seeds, cfg["reference_arm"])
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
        result["V2"] = score(np.stack(predictions["V2"]), refs["V2"], packs["V2"], spec["rated"], parent_cfg)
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
    with (args.base.parent / "peer-power-v1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.base.mkdir(exist_ok=False)
        identity = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                        script_sha256=i0.digest(__file__), protocol_sha256=i0.digest(CONFIG))
        cfg = i0.read(CONFIG)
        args.mode = "smoke"
        phase(args, cfg, identity)
        parent.require_smoke(args.base, identity)
        args.mode = "train"
        phase(args, cfg, identity)


if __name__ == "__main__":
    main()
