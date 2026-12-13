"""Fixed two-forecast mean and same-model-count controls on development windows."""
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
from scripts import run_peer_power as v1, run_peer_power_v2 as v2, run_peer_power_v4 as v4

CONFIG = ROOT / "configs/peer_power_v5.json"


def distance_features(obs, xy, from_deg, fraction):
    """Ablate the transit conversion while keeping the three-column geometry."""
    last = np.stack([obs["p10"], obs["w10"]], axis=-1).astype(float)
    xy = np.asarray(xy, float)
    direction = np.asarray(from_deg, float)
    nt, n, _ = last.shape
    if n < 2 or xy.shape != (n, 2) or not np.isfinite(xy).all() or direction.shape != (nt,):
        raise ValueError("Invalid arrival geometry or time axis")
    if not 0 < fraction <= 1 or obs["power"].shape != (nt, n) or obs["wind"].shape != (nt, n):
        raise ValueError("Invalid arrival coverage or observations")
    valid = (np.isfinite(last).all(2) & (last[:, :, 1] > 0)
             & np.isfinite(obs["power"]) & np.isfinite(obs["wind"]))
    out = np.full((nt, n, 3), np.nan, np.float32)
    # Coordinates are metres east/north. Meteorological FROM points toward the source.
    angle = np.deg2rad(direction)
    unit = np.column_stack((np.sin(angle), np.cos(angle)))
    for i in range(n):
        ids = np.flatnonzero(np.arange(n) != i)
        rows = np.flatnonzero(np.isfinite(direction) & (valid[:, ids].sum(1) >= fraction * len(ids)))
        if not len(rows):
            continue
        offsets = xy[ids] - xy[i]
        distance = np.linalg.norm(offsets, axis=1)
        if np.any(distance == 0):
            raise ValueError("Duplicate turbine coordinates")
        mask = valid[rows[:, None], ids]
        peers = last[rows[:, None], ids]
        along = unit[rows] @ offsets.T
        cosine = along / distance
        weights = np.where(mask & (cosine > 1e-8), cosine ** 2, 0.)
        total = weights.sum(1)
        support = np.where(total > 0, total, np.nan)
        projected = weights * (along / 1000.) / support[:, None]
        out[rows, i, 0] = projected.sum(1)
        delta = np.where(mask[:, :, None], peers, 0.) - last[rows, i, None, :]
        out[rows, i, 1:] = (projected[:, :, None] * delta).sum(1)
    return out


def paired_inputs(args, cfg, farm, packs, seeds):
    forecasts, audits = {}, {}
    for tag in ("v2", "v4"):
        ref = cfg["peer_runs"][tag]
        folder = args.logs / ref["previous"]
        done = i0.read(i0.checked(folder / "completed.json", ref["previous_completed_sha256"]))
        if (done["status"] != "COMPLETED" or done["identity"]["commit"] != ref["previous_commit"]
                or (folder / "failed.json").exists()):
            raise ValueError(f"Failed or wrong {tag} reference")
        registry = i0.read(i0.checked(folder / "registry.json", done["registry_sha256"]))
        audits[tag] = i0.read(i0.checked(folder / "results.json", done["results_sha256"]))["farms"][farm]["audit"]
        forecasts[tag] = {}
        for split in parent.EVAL:
            rel = f"{farm}/{split}.npz"
            with np.load(i0.checked(folder / rel, registry[rel]), allow_pickle=False) as a:
                if (x2.key_bytes(a) != x2.key_bytes(packs[split]) or not np.array_equal(a["seeds"], seeds)
                        or not np.array_equal(a["horizons"], i0.HORIZONS)):
                    raise ValueError(f"Misaligned {tag}/{rel}")
                forecasts[tag][split] = a["candidate"].astype(np.float64)
    return forecasts, audits


def combine(second, fourth, distance):
    """Each comparison uses the same number of models per forecast and no labels."""
    if second.ndim != 3 or second.shape[0] != 3 or second.shape[2] != 4:
        raise ValueError("Expected three seeds and four leads")
    if any(p.shape != second.shape or not np.isfinite(p).all() for p in (second, fourth, distance)):
        raise ValueError("Unaligned or invalid forecasts")
    return dict(candidate=(second + fourth) / 2.,
                two_seeds=(second + np.roll(second, -1, axis=0)) / 2.,
                no_time=(second + distance) / 2.)


def design(args, cfg, feature, protocol, farm, rated, packs, uv_run, receipt, audits):
    static = i0.static_table(args.data_root, farm, protocol)
    scaler = i0.load_scaler(args, farm, protocol)
    uv = i0.load_uv(uv_run, farm)
    end = i0.hour_stamp(protocol["splits"][farm]["V1"][0])
    start = i0.hour_stamp(feature["train_start"][farm])
    if args.mode == "smoke":
        start = end - feature["smoke"]["train_days"] * 24
    last = i0.hours_of(packs["V2"]["issue"]).max()
    hours, obs = v2.hourly_source(args, farm, static, receipt, start, last)
    angle, power = obs["angle"], obs["power"]
    if not np.array_equal(hours, np.arange(start, last + 1)):
        raise ValueError("SCADA hour grid is incomplete")
    delay = feature["direction"]["cycle_delay_hours"]
    forecast = i0.gfs_direction(uv, hours, delay, np.arange(5))
    observed, sector = g.causal_tables(hours, angle, power, forecast[:, 0], start, end, rated, feature)
    peers = v2.peer_features(obs, static["xy"], observed, cfg["minimum_peer_fraction"])
    arrival = v4.arrival_features(obs, static["xy"], observed, cfg["minimum_peer_fraction"])
    distance = distance_features(obs, static["xy"], observed, cfg["minimum_peer_fraction"])
    if not np.array_equal(np.isfinite(distance), np.isfinite(arrival)):
        raise ValueError("Distance control changed the peer coverage")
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
        tick_errors = v2.bind_ticks(pack, rows, unit, obs, scaler)
        extra = g.new_columns(issue, hours[rows], observed[rows], forecast[rows], unit,
                              sector[rows, unit], geometry, feature["geometry"]["half_width_deg"])
        base = g.arm_input(x2.tree_matrix(pack, "LUG", farm == "HoT"), extra, cfg["reference_arm"])
        tick = peers[rows, unit]
        new = arrival[rows, unit]
        expected = audits["v2"][name]["feature_sha256"] if args.mode == "train" else None
        matrix, recovered = v4.stack_checked(base, tick, new, expected)
        fourth_sha = hashlib.sha256(np.ascontiguousarray(matrix)).hexdigest()
        if args.mode == "train" and fourth_sha != audits["v4"][name]["feature_sha256"]:
            raise ValueError("Frozen v4 input mismatch")
        matrix[:, -4:-1] = distance[rows, unit]
        matrices[name] = matrix
        audit[name] = dict(keys=x2.key_bytes(pack), gfs_binding=bound, observed_error=errors,
                           tick_error=tick_errors, rows=len(rows), reconstructed_sha256={"v2": recovered, "v4": fourth_sha},
                           peer_finite_counts=np.isfinite(tick).sum(0),
                           arrival_finite_counts=np.isfinite(new).sum(0),
                           exposure_minutes_p10_p50_p90=np.nanquantile(new[:, 0], [.1, .5, .9]),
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
    prior, audits = paired_inputs(args, cfg, farm, packs, seeds)
    smoke = args.mode == "smoke"
    if smoke:
        for name in parent.EVAL:
            combine(prior["v2"][name], prior["v4"][name], prior["v2"][name])
        packs, _ = i0.smoke_subset(dict(protocol, smoke=feature["smoke"]), farm, packs, {}, x2)
        seeds = seeds[:1]
    matrix, audit = design(args, cfg, feature, protocol, farm, spec["rated"], packs, uv_run, receipt, audits)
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
    result = dict(full_cohort=cohort, audit=audit, fits=fits)
    for name in parent.EVAL:
        pack = packs[name]
        distance = np.stack(predictions[name])
        if smoke:
            store.put(f"{farm}/{name}.npz", distance=distance)
            continue
        second, fourth = prior["v2"][name], prior["v4"][name]
        blended = combine(second, fourth, distance)
        store.put(f"{farm}/{name}.npz", issue=pack["issue"], turbines=pack["turbines"], truth=pack["truth"],
                  horizons=i0.HORIZONS, seeds=seeds, distance=distance, **blended)
        if name == "V2":
            comparators = dict(V2=refs[name], vs_v2=second, vs_v4=fourth,
                               vs_two_seeds=blended["two_seeds"], vs_no_time=blended["no_time"])
            for tag, other in comparators.items():
                result[tag] = v1.score(blended["candidate"], other, pack, spec["rated"], parent_cfg)
            result["time_vs_distance"] = v1.score(fourth, distance, pack, spec["rated"], parent_cfg)
    return result


def phase(args, cfg, identity):
    import lightgbm as lgb

    start = time.monotonic()
    out = args.base / args.mode
    out.mkdir(exist_ok=False)
    i0.save(out / "launch.json", dict(identity, mode=args.mode, pid=os.getpid()))
    try:
        if cfg["blend"] != [.5, .5] or lgb.__version__ != cfg["lightgbm"] or cfg["development_only"] is not True:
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
            results["supported"] = {
                tag: all(farms[f][tag]["paired"]["ci95_low"] > 0 and
                         farms[f][tag]["checks"]["all_seeds_positive"] for f in feature["decision_farms"])
                for tag in ("vs_v2", "vs_v4", "vs_two_seeds", "vs_no_time", "time_vs_distance")}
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
    with (args.base.parent / "peer-power-v5.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.base.mkdir(exist_ok=False)
        identity = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                        script_sha256=i0.digest(__file__), protocol_sha256=i0.digest(CONFIG),
                        v1_sha256=i0.digest(v1.__file__), v2_sha256=i0.digest(v2.__file__),
                        v4_sha256=i0.digest(v4.__file__))
        cfg = i0.read(CONFIG)
        args.mode = "smoke"
        phase(args, cfg, identity)
        parent.require_smoke(args.base, identity)
        args.mode = "train"
        phase(args, cfg, identity)


if __name__ == "__main__":
    main()
