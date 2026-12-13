"""Development-only amplitude calibration and two fixed ensemble experiments."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_peer_power_v7 as v7

i0, v1, v6, parent, wjb, x2 = v7.i0, v7.v1, v7.v6, v7.parent, v7.wjb, v7.x2
CONFIG = ROOT / "configs/peer_power_v8_v10.json"


def previous(args, cfg, commit):
    """Enforce chain identity and completion before opening a new run."""
    prior = args.round - 1
    old = cfg["previous_commit"] if prior == 7 else commit
    folder = args.logs / f"peer_power_v{prior}" / (old[:7] + "_r1") / "train"
    receipt = folder / "completed.json"
    if prior == 7:
        i0.checked(receipt, cfg["previous_completed_sha256"])
    done = i0.read(receipt)
    if (done["status"] != "COMPLETED" or (folder / "failed.json").exists()
            or done["identity"]["commit"] != old):
        raise ValueError("Prior round incomplete or changed")
    if prior > 7 and (done["identity"]["round"] != prior
                      or done["identity"]["protocol_sha256"] != i0.digest(CONFIG)
                      or done["identity"]["script_sha256"] != i0.digest(__file__)):
        raise ValueError("Unexpected prior round")
    i0.checked(folder / "results.json", done["results_sha256"])
    registry = i0.read(i0.checked(folder / "registry.json", done["registry_sha256"]))
    for name, digest in registry.items():
        i0.checked(folder / name, digest)
    return i0.digest(receipt)


def design(base, anchor, rated, cfg):
    if (anchor.shape != (base.shape[1],) or base.shape != (3, len(anchor), 4)
            or not np.isfinite(base).all() or not np.isfinite(anchor).all() or rated <= 0):
        raise ValueError("Invalid issue power")
    change = base - anchor[None, :, None]
    return dict(amplitude=np.clip(change / (rated * cfg["ramp_scale"]), -1, 1),
                direction=np.sign(change), offset=np.ones_like(change))


def fit(pred, x, truth, issue, boundary, rated, cfg):
    """One scalar per seed. Share equal weight across leads and within each issue."""
    keep = v6.eligible(issue, boundary, cfg["embargo_hours"])
    if (not keep.any() or truth.shape != (len(issue), 4) or not np.isfinite(truth[keep]).all()
            or pred.shape != x.shape or pred.shape != (3, len(issue), 4)):
        raise ValueError("Bad calibration history")
    x = x[:, keep]
    _, ix, counts = np.unique(issue[keep], return_inverse=True, return_counts=True)
    weights = 1. / (4 * len(counts) * counts[ix.reshape(-1)])
    residual = (pred[:, keep] - truth[keep]) / rated
    lo = np.full(3, -float(cfg["coef_bound"]))
    hi = -lo
    for _ in range(48):
        b = (lo + hi) / 2
        sign = np.sign(residual + b[:, None, None] * x)
        grad = 2 * cfg["ridge"] * b + (weights[None, :, None] * x * sign).sum((1, 2))
        lo = np.where(grad <= 0, b, lo)
        hi = np.where(grad >= 0, b, hi)
    return (lo + hi) / 2


def correct(pred, anchor, rated, cfg, coefs):
    signals = design(pred, anchor, rated, cfg)
    out = {}
    for name, x in signals.items():
        b = coefs[name]
        if b.shape != (3,) or not np.isfinite(b).all() or (abs(b) > cfg["coef_bound"]).any():
            raise ValueError("Coefficient outside protocol")
        out[name] = pred + rated * b[:, None, None] * x
    out["naive"] = pred + .2 * (pred - anchor[None, :, None])
    return out


def ensemble(number, a, t, d):
    if (a.shape != t.shape or a.shape != d.shape or a.ndim != 3 or a.shape[0] != 3
            or a.shape[-1] != 4 or not all(np.isfinite(z).all() for z in (a, t, d))):
        raise ValueError("Invalid ensemble members")
    if number == 9:
        pair = a + np.roll(t, -1, axis=0)
        return dict(triple=(pair + np.roll(d, -2, axis=0)) / 3, same_seed=(a + t + d) / 3,
                    extra_v2=(pair + np.roll(a, -2, axis=0)) / 3,
                    extra_v4=(pair + np.roll(t, -2, axis=0)) / 3)
    if number != 10:
        raise ValueError("Unknown ensemble")
    ma, mt, md = [z.mean(0, keepdims=True) for z in (a, t, d)]
    pairs = (a + t) / 2
    return dict(six=(ma + mt) / 2, no_time=(ma + md) / 2, no_v2=(mt + md) / 2,
                three_v2=ma, three_v4=mt, omitted=(pairs.sum(0) - pairs) / 2)


def cohort(args, farm, spec, proto, sources, seeds, use_anchor):
    bounds = proto["splits"][farm]
    data = {}
    if use_anchor:
        packs, _, _ = wjb.load_dev(args, farm, spec, proto, dict(smoke=False))
        v1.check_split(packs, bounds)
    for split in ("V1", "V2"):
        keys, a, b = v6.load_rows(sources, farm, split, bounds, seeds, labels=split == "V1")
        anchor = None
        if use_anchor:
            p = packs[split]
            if any(not np.array_equal(p[k], keys[k]) for k in ("issue", "turbines", "truth") if k in keys):
                raise ValueError("Mismatched anchor cohort")
            anchor = p["anchor"].astype(float).reshape(-1)
            if len(anchor) != len(keys["issue"]) or not np.isfinite(anchor).all():
                raise ValueError("Missing issue power")
        data[split] = (keys, a, b, anchor)
    return data


def smoke(cfg, number):
    x = np.arange(120., dtype=float).reshape(3, 10, 4)
    if number == 8:
        issue = np.arange(10).astype("datetime64[h]").astype("datetime64[ns]")
        anchor = np.zeros(10)
        y = np.full((10, 4), 500.)
        z = design(x, anchor, 2050., cfg)
        c = {k: fit(x, s, y, issue, "1970-01-01T13", 2050., cfg) for k, s in z.items()}
        y[-1] = -1500  # issue 9 + h4 touches 13, issue 8 + h4 is eligible
        if not np.array_equal(c["amplitude"], fit(x, z["amplitude"], y, issue, "1970-01-01T13", 2050., cfg)):
            raise ValueError("Embargo failed")
        pred = correct(x, anchor, 2050., cfg, c)
    else:
        pred = ensemble(number, x, x + 1, x + 2)
    if not all(np.isfinite(pred[k]).all() for k in cfg["arms"][str(number)]):
        raise ValueError("Smoke failed")
    return dict(synthetic_only=True, round=number)

def scores(candidate, reference, pack, rated, ref):
    if candidate.shape[0] == 3:
        return v1.score(candidate, reference, pack, rated, ref)
    y = pack["truth"].astype(float)
    if (candidate.shape != (1, len(y), 4) or reference.shape not in ((1, len(y), 4), (3, len(y), 4))
            or not np.isfinite(candidate).all() or not np.isfinite(reference).all() or not y.var()):
        raise ValueError("Unexpected deployment dimensions")
    ac, ar = abs(candidate - y), abs(reference - y)
    pair = parent.comparison(ac[0], ar.mean(0), pack["issue"], ref["statistics"])
    differences = ar.mean((1, 2)) - ac.mean()
    positive = bool((differences > 0).all())
    return dict(reference=x2.metrics(reference, y, rated)["seed_mean"],
                candidate=x2.metrics(candidate, y, rated)["seed_mean"],
                reference_by_horizon=v1.by_horizon(reference, y),
                candidate_by_horizon=v1.by_horizon(candidate, y), paired=pair,
                one_deployment=True, gains_by_reference_kw=differences,
                checks=dict(all_references_positive=positive),
                passed=bool(positive and pair["ci95_low"] > 0
                            and pair["relative_gain"] >= ref["minimum_relative_gain"]))


def run(args, out, cfg, store):
    previous_cfg = i0.read(i0.checked(v7.CONFIG, cfg["v7_sha256"]))
    ref, feature, proto, farms, sources, folder, registry = v7.load_inputs(args, previous_cfg)
    seeds = ref["seeds"]
    number = args.round
    arms = cfg["arms"][str(number)]
    audit, future = {}, {}
    for farm, spec in farms.items():
        data = cohort(args, farm, spec, proto, sources, seeds, number == 8)
        keys, a, b, anchor = data["V1"]
        future[farm] = data["V2"]
        boundary = proto["splits"][farm]["V2"][0]
        keep = v6.eligible(keys["issue"], boundary, cfg["embargo_hours"])
        last = int(i0.hours_of(keys["issue"][keep]).max()) + 4
        earliest = int(i0.hours_of(future[farm][0]["issue"]).min())
        if last + cfg["embargo_hours"] > earliest or i0.hours_of(keys["issue"]).max() + 4 > earliest:
            raise ValueError("Calibration or parent overlaps evaluation")
        if number == 8:
            pred = (a + b["time"]) / 2
            signals = design(pred, anchor, spec["rated"], cfg)
            coefs = {k: fit(pred, x, keys["truth"], keys["issue"], boundary, spec["rated"], cfg)
                     for k, x in signals.items()}
        else:
            size = 3 if number == 9 else 6
            coefs = dict(equal_weights=np.full(size, 1 / size))
        store.put(f"{farm}/coefficients.npz", **coefs)
        audit[farm] = dict(last_label_hour=last, first_issue_hour=earliest,
                           v1_rows=int(keep.sum()), fitted=number == 8, coefficients=coefs)
    i0.save(out / "calibration_freeze.json", dict(files=store.registry.copy(), audit=audit))
    print("train rules frozen", flush=True)
    for farm, spec in farms.items():
        keys, a, b, anchor = future.pop(farm)
        rel = f"{farm}/coefficients.npz"
        with np.load(i0.checked(out / rel, store.registry[rel]), allow_pickle=False) as tab:
            if number == 8:
                forecast = correct((a + b["time"]) / 2, anchor, spec["rated"], cfg, tab)
            else:
                size = 3 if number == 9 else 6
                np.testing.assert_array_equal(tab["equal_weights"], np.full(size, 1 / size))
                forecast = ensemble(number, a, b["time"], b["distance"])
        if set(forecast) != set(arms) | ({"omitted"} if number == 10 else set()) or "truth" in keys:
            raise ValueError("Incorrect arms or label included")
        store.put(f"{farm}/V2.npz", **keys, **forecast)
        audit[farm].update(rows=len(keys["issue"]))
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
                    candidate = data[arms[0]]
                    others.update({k: data[k] for k in arms[1:]})
                    if number == 10:
                        error = abs(data["omitted"] - pack["truth"])
                        audit[farm]["leave_pair_out_mae"] = error.mean((1, 2))
        comparisons = {k: scores(candidate, other, pack, spec["rated"], ref)
                       for k, other in others.items()}
        results[farm] = dict(comparisons=comparisons, keys=x2.key_bytes(pack), audit=audit[farm])
        print(f"train {farm} scored", flush=True)
    decision = [results[f]["comparisons"] for f in feature["decision_farms"]]
    positive = "all_references_positive" if number == 10 else "all_seeds_positive"
    supported = {k: all(r[k]["paired"]["ci95_low"] > 0 and r[k]["checks"][positive]
                        for r in decision) for k in ("v5", "v6", *arms[1:])}
    return dict(round=number, farms=results, supported=supported, improved=supported["v5"] and supported["v6"],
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
            result = smoke(cfg, args.round) if args.mode == "smoke" else run(args, out, cfg, store)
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
    parser.add_argument("--round", type=int, required=True, choices=(8, 9, 10))
    args = parser.parse_args()
    args.logs = args.data_root / "outputs/logs"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if args.base != args.logs / f"peer_power_v{args.round}" / (commit[:7] + "_r1"):
        raise ValueError("Unexpected formal directory")
    cfg = i0.read(CONFIG)
    if cfg["development_only"] is not True:
        raise ValueError("Development only")
    predecessor = previous(args, cfg, commit)
    args.base.parent.mkdir(parents=True, exist_ok=True)
    with (args.base.parent / f"peer-power-v{args.round}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(args.base.parent.glob("*/train")):
            raise RuntimeError("Formal round already exists")
        args.base.mkdir(exist_ok=False)
        identity = dict(commit=commit, round=args.round, previous_receipt=predecessor,
                        script_sha256=i0.digest(__file__), protocol_sha256=i0.digest(CONFIG),
                        v1_sha256=i0.digest(v1.__file__), v6_sha256=i0.digest(v6.__file__),
                        v7_sha256=i0.digest(v7.__file__))
        args.mode = "smoke"
        phase(args, cfg, identity)
        parent.require_smoke(args.base, identity)
        args.mode = "train"
        phase(args, cfg, identity)


if __name__ == "__main__":
    main()
