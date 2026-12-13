"""Frozen v5 plus one calibrated scalar per paired weather signal. Development only."""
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
from scripts import run_peer_power as v1, run_peer_power_v6 as v6

CONFIG = ROOT / "configs/peer_power_v7.json"
ARMS = ("trend", "farm", "observed", "level")


def signals(p, cfg):
    """Use only the matched endpoints -3h and -1h. Observed speeds are already calibrated."""
    hours = i0.hours_of(p["issue"])
    age = np.asarray(p["age"])
    if not np.array_equal(age, hours - ((hours - 6) // 6) * 6):
        raise ValueError("Not the registered six-hour-delay forecast")
    n = len(hours)
    count = p["oS"].shape[1]
    for name, shape in [("oS", (n, count, 3)), ("gS", (n, count, 8)),
                        ("oF", (n, 3)), ("gF", (n, 13))]:
        if p[name].shape != shape or p[name + "_mask"].shape != shape:
            raise ValueError(f"Bad station axes for {name}")
    if count < 1 or p["cycle_ok"].shape != (n,):
        raise ValueError("Invalid station or cycle coverage")

    def endpoints(key, indices):
        value = p[key][..., indices].astype(float)
        mask = (p[key + "_mask"][..., indices] == 1) & np.isfinite(value)
        return np.where(mask, value, 0.), mask.all(-1)

    os_, os_ok = endpoints("oS", [0, 2])
    gs, gs_ok = endpoints("gS", [2, 4])
    of, of_ok = endpoints("oF", [0, 2])
    gf, gf_ok = endpoints("gF", [2, 4])
    roster = os_ok & gs_ok
    valid = (p["cycle_ok"] == 1) & of_ok & gf_ok & (roster.sum(1) >= cfg["min_fraction"] * count)
    bias = os_ - gs

    def median(x):
        result = np.zeros(n)
        if valid.any():
            result[valid] = np.nanmedian(np.where(roster[valid], x[valid], np.nan), axis=1)
        return result

    return dict(trend=median(bias[:, :, 1] - bias[:, :, 0]),
                farm=np.where(valid, (of[:, 1] - gf[:, 1]) - (of[:, 0] - gf[:, 0]), 0.),
                observed=median(os_[:, :, 1] - os_[:, :, 0]), level=median(bias[:, :, 1])), valid


def design(pred, signal, rated, cfg):
    if (not np.isfinite(rated) or rated <= 0 or pred.shape != (3, len(signal), 4)
            or signal.ndim != 1 or not np.isfinite(signal).all() or not np.isfinite(pred).all()):
        raise ValueError("Invalid paired inputs")
    q = np.clip(pred / rated, 0., 1.)
    x = np.clip(signal / cfg["wind_scale_ms"], -1., 1.)
    return 4 * q * (1 - q) * x[None, :, None] * np.asarray(cfg["lead_factor"])


def calibrate(pred, signal, truth, issue, boundary, rated, cfg):
    """Bisection on the monotone subgradient of issue-balanced MAE plus ridge."""
    keep = v6.eligible(issue, boundary, cfg["embargo_hours"])
    if not keep.any() or truth.shape != (len(issue), 4) or not np.isfinite(truth[keep]).all():
        raise ValueError("Invalid calibration history")
    x = design(pred[:, keep], signal[keep], rated, cfg)
    _, ix, n = np.unique(issue[keep], return_inverse=True, return_counts=True)
    weights = 1. / (4 * len(n) * n[ix.reshape(-1)])
    scaled = (pred[:, keep] - truth[keep]) / rated
    lo = np.full(3, -float(cfg["coef_bound"]))
    hi = -lo
    for _ in range(48):
        b = (lo + hi) / 2
        gradient = 2 * cfg["ridge"] * b + (
            weights[None, :, None] * x * np.sign(scaled + b[:, None, None] * x)).sum((1, 2))
        lo = np.where(gradient <= 0, b, lo)
        hi = np.where(gradient >= 0, b, hi)
    return (lo + hi) / 2


def apply(pred, signal, coef, rated, cfg):
    if coef.shape != (3,) or not np.isfinite(coef).all() or np.any(np.abs(coef) > cfg["coef_bound"]):
        raise ValueError("Invalid frozen coefficients")
    return pred + rated * coef[:, None, None] * design(pred, signal, rated, cfg)


def smoke(cfg):
    hours = np.arange(10).astype("datetime64[h]").astype("datetime64[ns]")
    pred = np.full((3, 10, 4), 1000.)
    y = np.full((10, 4), 1100.)
    s = np.full(10, 2.)
    coef = calibrate(pred, s, y, hours, "1970-01-01T13", 2000., cfg)
    y[-1] = -100
    after = calibrate(pred, s, y, hours, "1970-01-01T13", 2000., cfg)
    if not np.array_equal(coef, after) or not np.all(apply(pred, s, coef, 2000., cfg) > pred):
        raise ValueError("Calibration smoke failed")
    return dict(synthetic_only=True, embargo=True)


def load_inputs(args, cfg):
    if cfg["development_only"] is not True or tuple(cfg["arms"]) != ARMS or cfg["basis"] != "v5":
        raise ValueError("Unexpected scope or arms")
    prev = i0.read(i0.checked(v6.CONFIG, cfg["v6_protocol_sha256"]))
    ref = i0.read(i0.checked(parent.PROTOCOL, prev["parent_protocol_sha256"]))
    feature = i0.read(i0.checked(g.PROTOCOL, ref["g1k_protocol_sha256"]))
    proto, x1p = parent.load_inputs(args, ref, feature)[:2]
    old = i0.read(i0.checked(v6.v5.CONFIG, prev["previous_protocol_sha256"]))
    sources = v6.sources(args.logs, prev, old)
    info = cfg["v6_run"]
    folder = args.logs / info["previous"]
    done = i0.read(i0.checked(folder / "completed.json", info["previous_completed_sha256"]))
    if (done["status"] != "COMPLETED" or (folder / "failed.json").exists()
            or done["identity"]["commit"] != info["previous_commit"]):
        raise ValueError("Wrong v6 reference")
    registry = i0.read(i0.checked(folder / "registry.json", done["registry_sha256"]))
    farms = x2.farms(x1p)
    if set(farms) != {"Kelmarsh", "Penmanshiel", "HoT"}:
        raise ValueError("Unexpected farms")
    return ref, feature, proto, farms, sources, folder, registry


def weather_inputs(args, farm, spec, proto, sources, seeds):
    packs, _, _ = wjb.load_dev(args, farm, spec, proto, dict(smoke=False))
    v1.check_split(packs, proto["splits"][farm])
    del packs["train"]
    weather = {}
    for split in ("V1", "V2"):
        p = packs[split]
        keys, a, b = v6.load_rows(sources, farm, split, proto["splits"][farm], seeds, labels=(split == "V1"))
        if any(not np.array_equal(keys[key], p[key]) for key in ("issue", "turbines", "truth") if key in keys):
            raise ValueError("Weather and peer inputs differ")
        cols = {name: p[name] for name in ("oS", "gS", "oF", "gF", "oS_mask", "gS_mask",
                                             "oF_mask", "gF_mask", "age", "cycle_ok")}
        weather[split] = (keys, (a + b["time"]) / 2, dict(issue=keys["issue"], **cols))
    return weather


def run(args, out, cfg, store):
    ref, feature, proto, farms, sources, folder, registry = load_inputs(args, cfg)
    seeds = ref["seeds"]
    audit, future = {}, {}
    for farm, spec in farms.items():
        historical = weather_inputs(args, farm, spec, proto, sources, seeds)
        future[farm] = historical["V2"]
        keys, pred, raw = historical["V1"]
        flow, valid = signals(raw, cfg)
        boundary = proto["splits"][farm]["V2"][0]
        keep = v6.eligible(keys["issue"], boundary, cfg["embargo_hours"])
        last = int(i0.hours_of(keys["issue"][keep]).max()) + 4
        earliest = int(i0.hours_of(future[farm][0]["issue"]).min())
        if last + cfg["embargo_hours"] > earliest or i0.hours_of(keys["issue"]).max() + 4 > earliest:
            raise ValueError("Calibration or parent overlaps evaluation")
        coefs = {k: calibrate(pred, flow[k], keys["truth"], keys["issue"], boundary, spec["rated"], cfg)
                 for k in ARMS}
        store.put(f"{farm}/coefficients.npz", **coefs)
        audit[farm] = dict(last_label_hour=last, first_issue_hour=earliest,
                           v1_rows=int(keep.sum()), v1_available=int(valid[keep].sum()), coefficients=coefs)
    i0.save(out / "calibration_freeze.json", dict(files=store.registry.copy(), audit=audit))
    print("train V1 coefficients frozen", flush=True)
    for farm, spec in farms.items():
        keys, base, raw = future.pop(farm)
        flow, valid = signals(raw, cfg)
        rel = f"{farm}/coefficients.npz"
        with np.load(i0.checked(out / rel, store.registry[rel]), allow_pickle=False) as tab:
            forecast = {k: apply(base, flow[k], tab[k], spec["rated"], cfg) for k in ARMS}
        store.put(f"{farm}/V2.npz", **keys, **forecast, available=valid)
        audit[farm].update(rows=len(valid), available=int(valid.sum()))
    i0.save(out / "prediction_freeze.json", dict(files=store.registry.copy(), audit=audit))
    print("train V2 forecasts frozen", flush=True)
    results = {}
    for farm, spec in farms.items():
        pack, a, b = v6.load_rows(sources, farm, "V2", proto["splits"][farm], seeds, labels=True)
        others = dict(B_vec=pack["reference"], v5=(a + b["time"]) / 2)
        for root, reg, rel in [(folder, registry, f"{farm}/time_V2.npz"),
                               (out, store.registry, f"{farm}/V2.npz")]:
            with np.load(i0.checked(root / rel, reg[rel]), allow_pickle=False) as data:
                if any(not np.array_equal(data[k], pack[k]) for k in ("issue", "turbines", "seeds", "horizons")):
                    raise ValueError("Score keys changed")
                if root == folder:
                    if not np.array_equal(data["equal"], others["v5"]):
                        raise ValueError("Baseline differs")
                    others["v6"] = data["dynamic"]
                else:
                    candidate = data["trend"]
                    others.update({k: data[k] for k in ARMS[1:]})
        comparisons = {k: v1.score(candidate, other, pack, spec["rated"], ref)
                       for k, other in others.items()}
        results[farm] = dict(comparisons=comparisons, keys=x2.key_bytes(pack), audit=audit[farm])
        print(f"train {farm} scored", flush=True)
    decision = [results[f]["comparisons"] for f in feature["decision_farms"]]
    supported = {k: all(r[k]["paired"]["ci95_low"] > 0 and r[k]["checks"]["all_seeds_positive"]
                        for r in decision) for k in ("v5", "v6", *ARMS[1:])}
    return dict(farms=results, supported=supported, improved=supported["v5"] and supported["v6"],
                mechanism=all(supported.values()), passed=all(r["B_vec"]["passed"] for r in decision))


def phase(args, cfg, identity):
    start = time.monotonic()
    out = args.base / args.mode
    out.mkdir(exist_ok=False)
    i0.save(out / "launch.json", dict(identity, mode=args.mode, pid=os.getpid()))
    try:
        store = i0.Store(out)
        with wjb.dev_only():
            guard = wjb.guard_controls()
            result = smoke(cfg) if args.mode == "smoke" else run(args, out, cfg, store)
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
    with (args.base.parent / "peer-power-v7.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(args.base.parent.glob("*/train")):
            raise RuntimeError("Formal round already exists")
        args.base.mkdir(exist_ok=False)
        identity = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                        script_sha256=i0.digest(__file__), protocol_sha256=i0.digest(CONFIG),
                        v1_sha256=i0.digest(v1.__file__), v6_sha256=i0.digest(v6.__file__))
        cfg = i0.read(CONFIG)
        args.mode = "smoke"
        phase(args, cfg, identity)
        parent.require_smoke(args.base, identity)
        args.mode = "train"
        phase(args, cfg, identity)


if __name__ == "__main__":
    main()
