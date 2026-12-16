"""V25–27 prequential development evaluation, matched by turbine and origin."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import sklearn

import adaptive
from adaptive import HERE, dep, replay

study, lib = dep.study, dep.lib
ROOT = "joint_v25_r1"
PINS = dict(rounds="6063840d2f9d85f8abd8222a864a8dda50be9eb3ac1ae534350eba59495e1ab3",
            audit="b5f6486ce03e9b70b5317668164c964a752df401b730353d96b6e8b8a352270f")
COMMON = ("v22", "v24", "hard", "gaussian", "sim")
COMPARISONS = {
    "v25": COMMON + ("soft", "vs_only", "pooled"),
    "v26": COMMON + ("v25", "no_deduction", "no_drift", "half"),
    "v27": COMMON + ("v26", "v25", "adaptive", "fixed", "residual", "no_seam", "unguarded"),
}
ARMS = set(COMPARISONS).union(*COMPARISONS.values())
GROUPS = ("v15", "strong", "early")


def inputs(logs):
    for key, sha in PINS.items():
        source = logs / replay.ROOT / key
        lib.archive(source, sha)
        for name, digest in json.loads((source/"results.json").read_bytes())["files"].items():
            assert lib.digest(dep.HERE/name) == digest, name
    return replay.inputs(logs)


def describe(test, old, pred, trace):
    t = test["time"]
    high = test["anchor"] >= .94
    masks = {"high": high, "other": ~high}
    for i, part in enumerate(np.array_split(np.unique(t), 4)):
        masks[f"high_q{i+1}"] = high & np.isin(t, part)
    values = {"truth": test["y"], "target24": old["target"],
              "target25": old["target"]+trace["bias"], "rolling": trace["target"],
              "corrected": trace["target"]+trace["adaptive_bias"],
              **{k:pred[k] for k in ("v22", "v24", "v25", "v26", "adaptive", "v27")}}
    result = {}
    for tag, use in masks.items():
        if not use.any():
            continue
        item = dict(n=int(use.sum()), origins=len(np.unique(t[use])))
        for key in ("effective", "alpha", "adaptive_alpha"):
            item[key] = float(trace[key][use].mean())
            item[key+"_zero"] = float((trace[key][use] == 0).mean())
        for key, moments in values.items():
            item[key] = float(moments[use, :6].mean())
            item[key+"_b10"] = float(moments[use, 7].mean())
        result[tag] = item
    return result


def run_one(logs, folder, roots, farm, group, delay, lock):
    train, test, raw = replay.split_rows(logs, roots, farm, group, delay, lock)
    filename = f"{group}_{farm}_{delay}.npz"
    with np.load(logs/replay.ROOT/"rounds"/filename) as z:
        for key in ("time", "rows"):
            np.testing.assert_array_equal(test[key], z[key])
        old = {k:z[k] for k in ("v22", "v24", "w22", "target")}
    pred, trace = adaptive.estimate(train, test, raw, lib.FARMS[farm][1], old)
    assert set(pred) == ARMS
    np.savez(folder/filename, time=test["time"], rows=test["rows"], **pred, **trace)
    losses = {k:study.cost(test["y"], p) for k, p in pred.items()}
    diagnostics = describe(test, old, pred, trace)
    print("fit", group, farm, delay, len(train["time"]), len(raw), len(trace["fits"]), flush=True)
    return test["time"], losses, test["anchor"]>=.94, diagnostics, trace["fits"]


def aggregate(parts):
    t, _, high, first, fits = parts[0]
    for timestamps, _, mask, diag, refits in parts[1:]:
        np.testing.assert_array_equal(t, timestamps)
        np.testing.assert_array_equal(high, mask)
        np.testing.assert_array_equal(fits, refits)
        assert diag.keys() == first.keys()
    costs = {k:np.stack([p[1][k] for p in parts]) for k in sorted(ARMS)}
    avg = {key:v.mean(axis=0) for key, v in costs.items()}
    result = {"fits":fits.tolist(), "diagnostics":{}, "contributions":{}, "retention":{}}
    for tag, row in first.items():
        result["diagnostics"][tag] = {k:float(np.mean([p[3][tag][k] for p in parts])) for k in row}
    # Keep all origins in the time blocks, including those with zero high-power rows.
    for tag, mask in (("high",high), ("other",~high)):
        if not mask.any():
            continue
        table = {}
        for name in ("v24", "v25", "v26", "v27", "adaptive", "hard", "unguarded"):
            delta = avg["v22"][:,0]-avg[name][:,0]
            table[name] = dict(within=float(delta[mask].mean()),
                               contribution=study.audit.previous.intervals(t, delta*mask))
        result["contributions"][tag] = table
    reference = avg["v22"][:,0]-avg["v24"][:,0]
    for name, refs in COMPARISONS.items():
        rec = study.summarize(t, {k:avg[k] for k in (name, *refs)}, name, refs)
        for ref in refs:
            delta = (costs[ref] - costs[name]).mean(axis=1)
            for j, key in enumerate(study.METRICS):
                rec[ref][key]["delays"] = delta[:,j].tolist()
        result[name] = rec
        gain = avg["v22"][:,0]-avg[name][:,0]
        margin = study.audit.previous.intervals(t, gain-.8*reference)
        margin["ratio"] = float(gain.mean()/reference.mean()) if reference.mean()>0 else None
        result["retention"][name] = margin
    return result


def objective(farms, name):
    ret = {f:s["retention"][name] for f, s in farms.items() if f != "HoT"}
    assert set(ret) == {"Kelmarsh", "Penmanshiel"}
    preserved = all(r["ratio"] is not None and r["mean"]>=0 for r in ret.values())
    hot = farms["HoT"][name]
    fixed = hot["v22"]["vs"]["mean"] >= 0
    significant = min(hot["v24"]["vs"][k][0] for k in ("d7", "t8"))>0
    return dict(preserved=preserved, recovered=fixed, above_v24=significant,
                passed=preserved and fixed and significant)


def run(logs, folder):
    roots, locks = inputs(logs)
    scores, decisions, goals = {}, {}, {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for group in GROUPS:
            model = "v15" if group=="early" else group
            jobs = {farm:[pool.submit(run_one, logs, folder, roots, farm, group, d, lock)
                          for d in range(5)] for farm,lock in locks[model].items()}
            farms = {}
            for farm, futures in jobs.items():
                section = aggregate([job.result() for job in futures])
                farms[farm] = section
                print("vs_v22", group, farm, [round(section[v]["v22"]["vs"]["mean"]*1e6, 3)
                                              for v in COMPARISONS], flush=True)
            scores[group] = farms
            decisions[group] = {v:study.decisions({f:s[v] for f,s in farms.items()}, refs)
                                for v, refs in COMPARISONS.items()}
            if group != "early":
                goals[group] = {v:objective(farms,v) for v in COMPARISONS}
    return dict(scores=scores, decisions=decisions, goals=goals, sources=PINS,
                numpy=np.__version__, sklearn=sklearn.__version__)


def execute(stage, function, scripts):
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, required=True)
    if stage != "rounds":
        parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    logs = args.logs.resolve(strict=True)
    destination = logs / ROOT / stage
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="."+stage) as tmp:
        folder = Path(tmp)
        if stage != "rounds":
            lib.archive(logs/ROOT/"rounds", args.pin)
        result = function(logs, folder)
        if stage != "rounds":
            result["source"] = args.pin
        print("seconds", round(time.monotonic()-start, 2), flush=True)
        result["files"] = {s:lib.digest(HERE/s) for s in scripts}
        replay.source.write(folder/"results.json", result)
        manifest = {p.name:lib.digest(p) for p in sorted(folder.iterdir())}
        replay.source.write(folder/"sha256.json", manifest)
        folder.rename(destination)
        print("complete", stage, lib.digest(destination/"sha256.json"), flush=True)


if __name__ == "__main__":
    execute("rounds", run, ["PLAN.md", "adaptive.py", "run_adaptive.py", "test_adaptive.py"])
