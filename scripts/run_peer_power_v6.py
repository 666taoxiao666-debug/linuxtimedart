"""Development-only, frozen historical reliability gates for two-forecast blends."""
import argparse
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
from scripts import run_peer_power as v1, run_peer_power_v5 as v5

CONFIG = ROOT / "configs/peer_power_v6.json"
PAIRS = ("time", "distance", "cyclic")
EQUAL = ("candidate", "no_time", "two_seeds")


def eligible(issue, boundary, embargo):
    """Whole four-lead windows, including the reporting delay."""
    if embargo < 1:
        raise ValueError("Insufficient reporting delay")
    return i0.hours_of(issue) + 4 + embargo <= i0.hour_stamp(boundary)


def states(a, b, rated, cfg):
    if (a.ndim != 3 or a.shape != b.shape or a.shape[0] != 3 or a.shape[2] != 4
            or not a.shape[1] or not np.isfinite(a).all() or not np.isfinite(b).all()
            or not np.isfinite(rated) or rated <= 0):
        raise ValueError("Invalid paired forecasts")
    level = np.searchsorted(np.asarray(cfg["band_edges"]) * rated, (a + b) / 2, side="right")
    disagree = np.abs(b - a) >= rated * cfg["spread_fraction"]
    return 4 * level + 2 * disagree + (b > a)


def weight_table(issue_index, cells, votes, size, cfg):
    # One mean vote per issue within each cell, irrespective of turbine count.
    ids = issue_index * size + cells
    used, counts = np.unique(ids, return_counts=True)
    means = np.bincount(ids, weights=votes)[used] / counts
    n = np.bincount(used % size, minlength=size)
    total = np.bincount(used % size, weights=means, minlength=size)
    floor = cfg["weight_floor"]
    weight = .5 + .5 * total / (n + cfg["prior_issues"])
    return np.clip(weight, floor, 1 - floor), n


def calibrate(a, b, y, issue, rated, boundary, cfg):
    cells = states(a, b, rated, cfg)
    if y.shape != a.shape[1:] or issue.shape != (len(y),) or not np.isfinite(y).all():
        raise ValueError("Invalid calibration rows")
    keep = eligible(issue, boundary, cfg["embargo_hours"])
    if not keep.any():
        raise ValueError("No historical rows")
    ix = np.unique(issue[keep], return_inverse=True)[1].reshape(-1)
    first, second, target = a[:, keep], b[:, keep], y[keep]
    vote = (np.abs(first - target) - np.abs(second - target)) / np.maximum(
        np.abs(first - second), rated * cfg["spread_fraction"])
    tables = {}
    for name, size in (("static", 1), ("dynamic", 12)):
        weight = np.empty((3, 4, size))
        counts = np.empty_like(weight, dtype=np.int64)
        for s in range(3):
            for h in range(4):
                group = cells[s, keep, h] if size > 1 else np.zeros_like(ix)
                weight[s, h], counts[s, h] = weight_table(ix, group, vote[s, :, h], size, cfg)
        tables[name] = weight
        tables[name + "_issues"] = counts
    return tables


def predict(a, b, tables, rated, cfg):
    """Pointwise lookup. No target, time-series history, or inter-row normalization."""
    cells = states(a, b, rated, cfg)
    result = {"equal": (a + b) / 2}
    for name, size in (("static", 1), ("dynamic", 12)):
        table = tables[name]
        if (table.shape != (3, 4, size) or not np.isfinite(table).all()
                or table.min() < cfg["weight_floor"] or table.max() > 1 - cfg["weight_floor"]):
            raise ValueError("Invalid frozen weights")
        weight = table[np.arange(3)[:, None, None], np.arange(4), cells if size == 12 else cells * 0]
        result[name] = a + weight * (b - a)
        result[name + "_weight"] = weight
    return result


def sources(logs, cfg, old):
    specs = dict(old["peer_runs"], v5=cfg["v5"],
                 B_vec=dict(previous=old["reference"],
                            previous_completed_sha256=old["reference_completed_sha256"]))
    sources_by_tag = {}
    for tag, spec in specs.items():
        folder = logs / spec["previous"]
        done = i0.read(i0.checked(folder / "completed.json", spec["previous_completed_sha256"]))
        if (done["status"] != "COMPLETED" or (folder / "failed.json").exists()
                or (tag != "B_vec" and done["identity"]["commit"] != spec["previous_commit"])):
            raise ValueError(f"Invalid source run: {tag}")
        sources_by_tag[tag] = folder, i0.read(i0.checked(folder / "registry.json", done["registry_sha256"]))
    return sources_by_tag


def load_rows(inputs, farm, split, bounds, seeds, labels=False):
    if split not in ("V1", "V2") or farm not in ("Kelmarsh", "Penmanshiel", "HoT"):
        raise ValueError("Development scope only")
    rel = f"{farm}/{split}.npz"
    keys = ["issue", "turbines", "horizons", "seeds"]
    if labels:
        keys.append("truth")
    pack = {}
    secondaries = {}
    archived = {}
    for tag in ("v2", "v4", "v5", "B_vec"):
        folder, registry = inputs[tag]
        with np.load(i0.checked(folder / rel, registry[rel]), allow_pickle=False) as arr:
            if not pack:
                pack = {k: arr[k] for k in keys}
            elif any(not np.array_equal(pack[k], arr[k]) for k in keys):
                raise ValueError(f"Misaligned {tag}/{rel}")
            if tag == "v2":
                first = arr["candidate"].astype(float)
            elif tag == "v4":
                secondaries["time"] = arr["candidate"].astype(float)
            elif tag == "v5":
                secondaries["distance"] = arr["distance"].astype(float)
                archived = {k: arr[k] for k in EQUAL}
            elif labels and split == "V2":
                pack["reference"] = np.stack([arr[f"B_vec_{s}"] for s in seeds]).astype(float)
    if not np.array_equal(pack["seeds"], seeds) or not np.array_equal(pack["horizons"], i0.HORIZONS):
        raise ValueError("Wrong seed or horizon")
    issue = i0.hours_of(pack["issue"])
    unit = pack["turbines"]
    lo, hi = map(i0.hour_stamp, bounds[split])
    if (issue.ndim != 1 or unit.shape != issue.shape or not len(issue)
            or len(np.unique(np.stack([issue, unit], axis=1), axis=0)) != len(issue)
            or issue.min() < lo or issue.max() + 4 > hi or first.shape != (3, len(issue), 4)):
        raise ValueError(f"Invalid development cohort {rel}")
    if labels and (pack["truth"].shape != (len(issue), 4) or not np.isfinite(pack["truth"]).all()):
        raise ValueError("Invalid truth")
    secondaries["cyclic"] = np.roll(first, -1, axis=0)
    for k, name in zip(PAIRS, EQUAL):
        if secondaries[k].shape != first.shape or not np.array_equal((first + secondaries[k]) / 2, archived[name]):
            raise ValueError(f"Frozen v5 control differs: {name}")
    return pack, first, secondaries


def smoke(cfg):
    issue = np.arange(14).astype("datetime64[h]").astype("datetime64[ns]")
    a = np.full((3, len(issue), 4), 100.)
    b = a + 100
    y = b[0].copy()
    gate = calibrate(a, b, y, issue, 2050, "1970-01-01T17", cfg)
    y[-1] = -100
    changed = calibrate(a, b, y, issue, 2050, "1970-01-01T17", cfg)
    if any(not np.array_equal(gate[k], changed[k]) for k in gate):
        raise ValueError("Boundary label leak")
    pred = predict(a, b, gate, 2050, cfg)
    if not (pred["dynamic"] > pred["equal"]).all():
        raise ValueError("Bad reliability direction")
    return dict(synthetic_only=True, embargo=True)


def run(args, out, cfg, store):
    main_cfg = i0.read(i0.checked(parent.PROTOCOL, cfg["parent_protocol_sha256"]))
    feature = i0.read(i0.checked(g.PROTOCOL, main_cfg["g1k_protocol_sha256"]))
    protocol = i0.read(i0.checked(i0.PROTOCOL, feature["i0_protocol_sha256"]))
    x1p = i0.read(i0.checked(ROOT / "configs/x1_protocol.json", feature["x1_protocol_sha256"]))
    old = i0.read(i0.checked(v5.CONFIG, cfg["previous_protocol_sha256"]))
    inputs = sources(args.logs, cfg, old)
    farms = x2.farms(x1p)
    if set(farms) != {"Kelmarsh", "Penmanshiel", "HoT"} or cfg["development_only"] is not True:
        raise ValueError("Invalid scope")
    gate = cfg["gate"]
    seeds = main_cfg["seeds"]
    audit = {}
    for farm, spec in farms.items():
        bounds = protocol["splits"][farm]
        if bounds["V1"][1] != bounds["V2"][0]:
            raise ValueError("Inconsistent boundaries")
        pack, first, seconds = load_rows(inputs, farm, "V1", bounds, seeds, labels=True)
        issue = pack["issue"]
        boundary = bounds["V2"][0]
        use = eligible(issue, boundary, gate["embargo_hours"])
        for k in PAIRS:
            tables = calibrate(first, seconds[k], pack["truth"], issue, spec["rated"], boundary, gate)
            store.put(f"{farm}/{k}.npz", **tables)
        audit[farm] = dict(calibration_rows=int(use.sum()), excluded=len(use) - int(use.sum()),
                           last_label_hour=int(i0.hours_of(issue[use]).max()) + 4,
                           parent_last_label_hour=int(i0.hours_of(issue).max()) + 4)
    i0.save(out / "calibration_freeze.json", dict(files=store.registry.copy(), audit=audit))
    print("train V1 tables frozen", flush=True)

    for farm, spec in farms.items():
        pack, first, seconds = load_rows(inputs, farm, "V2", protocol["splits"][farm], seeds)
        earliest = int(i0.hours_of(pack["issue"]).min())
        if (audit[farm]["last_label_hour"] + gate["embargo_hours"] > earliest
                or audit[farm]["parent_last_label_hour"] > earliest):
            raise ValueError("Calibration overlaps evaluation")
        audit[farm].update(first_issue_hour=earliest, rows=len(pack["issue"]))
        for k in PAIRS:
            rel = f"{farm}/{k}.npz"
            with np.load(i0.checked(out / rel, store.registry[rel]), allow_pickle=False) as tables:
                predictions = predict(first, seconds[k], tables, spec["rated"], gate)
            store.put(f"{farm}/{k}_V2.npz", **pack, **predictions)
    i0.save(out / "prediction_freeze.json", dict(files=store.registry.copy(), audit=audit))
    print("train V2 predictions frozen before scoring", flush=True)

    results = {}
    for farm, spec in farms.items():
        pack, _, _ = load_rows(inputs, farm, "V2", protocol["splits"][farm], seeds, labels=True)
        controls, weights = {}, {}
        for k in PAIRS:
            rel = f"{farm}/{k}_V2.npz"
            with np.load(i0.checked(out / rel, store.registry[rel]), allow_pickle=False) as frozen:
                if any(not np.array_equal(frozen[key], pack[key]) for key in ("issue", "turbines", "seeds", "horizons")):
                    raise ValueError("Prediction keys changed")
                controls[k] = {name: frozen[name] for name in ("equal", "static", "dynamic")}
                weights[k] = np.quantile(frozen["dynamic_weight"], [.05, .5, .95])
        candidate = controls["time"]["dynamic"]
        comparisons = {"B_vec": (candidate, pack["reference"])}
        for k in PAIRS:
            for tag in ("equal", "static"):
                comparisons[f"{k}_vs_{tag}"] = (controls[k]["dynamic"], controls[k][tag])
            if k != "time":
                comparisons["vs_" + k] = (candidate, controls[k]["dynamic"])
        stats = {name: v1.score(new, ref, pack, spec["rated"], main_cfg)
                 for name, (new, ref) in comparisons.items()}
        results[farm] = dict(audit=audit[farm], keys=x2.key_bytes(pack), comparisons=stats,
                             weight_p05_p50_p95=weights)
        print(f"train {farm} scored", flush=True)
    decision = [results[f]["comparisons"] for f in feature["decision_farms"]]
    supported = {
        name: all(row[name]["paired"]["ci95_low"] > 0 and row[name]["checks"]["all_seeds_positive"]
                  for row in decision)
        for name in decision[0] if name != "B_vec"}
    dynamic = supported["time_vs_equal"] and supported["time_vs_static"]
    return dict(farms=results, supported=supported, dynamic=dynamic,
                preferred=dynamic and supported["vs_distance"] and supported["vs_cyclic"],
                passed=all(row["B_vec"]["passed"] for row in decision))


def phase(args, cfg, identity):
    start = time.monotonic()
    out = args.base / args.mode
    out.mkdir(exist_ok=False)
    i0.save(out / "launch.json", dict(identity, mode=args.mode, pid=os.getpid()))
    try:
        store = i0.Store(out)
        with wjb.dev_only():
            guard = wjb.guard_controls()
            result = smoke(cfg["gate"]) if args.mode == "smoke" else run(args, out, cfg, store)
        result.update(guard=guard, minutes=(time.monotonic() - start) / 60)
        if args.mode == "train":
            for name in ("calibration_freeze.json", "prediction_freeze.json"):
                store.registry[name] = i0.digest(out / name)
        for path, sha in store.registry.items():
            i0.checked(out / path, sha)
        i0.save(out / "results.json", result)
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
    with (args.base.parent / "peer-power-v6.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(args.base.parent.glob("*/train")):
            raise RuntimeError("Formal round already exists")
        args.base.mkdir(exist_ok=False)
        identity = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                        script_sha256=i0.digest(__file__), protocol_sha256=i0.digest(CONFIG),
                        v1_sha256=i0.digest(v1.__file__), v5_sha256=i0.digest(v5.__file__))
        cfg = i0.read(CONFIG)
        args.mode = "smoke"
        phase(args, cfg, identity)
        parent.require_smoke(args.base, identity)
        args.mode = "train"
        phase(args, cfg, identity)


if __name__ == "__main__":
    main()
