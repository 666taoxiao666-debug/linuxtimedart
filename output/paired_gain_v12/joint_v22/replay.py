"""Run the registered rounds on identical turbine-origin rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import sklearn

from dependence import HERE, estimate, laws, lib, paths, study, verify
from matched import MID

ROOT = "joint_v22_r1"
SOURCES = dict(verify.PINS, matched="a7ea44bfeb52073415c7f1914fe2d3e1362e5cbd8aa6497931ef8e087f0f1f6f")
MAIN = ("v22", "v23", "v24")
COMMON = ("v21", "c21", "sim", "gaussian")
COMPARISONS = {
    "v22": COMMON + ("anchor", "static", "shape"),
    "v23": COMMON + ("v22", "no_weather", "no_state", "no_distribution", "direct",
                     "sim_projection", "gaussian_projection"),
    "v24": COMMON + ("v22", "v23", "whole", "same", "opposite", "average", "middle"),
}
HOUR = paths.HOUR
source = study.audit.source


def inputs(logs):
    base = logs / study.NAME
    for stage, digest in SOURCES.items():
        lib.archive(base / stage, digest)
    lib.archive(logs / source.RUN / "dev", study.audit.previous.PINS["dev"])
    return source.archives(logs), json.loads((base / "v19/selection.json").read_bytes())


def read(logs, roots, farm, model, split, delay, lock):
    ref = source.reference(logs, farm, split, False)
    rated = lib.FARMS[farm][1]
    data, cells, _, _ = source.load_inputs(roots, ref, farm, split)
    filename = f"{farm}_{model}_{split}_{delay}.npz"
    with np.load(logs / study.NAME / "v19" / filename) as z:
        obj = {key: z[key] for key in ("rows", "time", "context", "y", "v17", "sim",
                                      "gaussian", *laws.ENDS, *laws.SHAPE)}
        rows, ids = obj["rows"], z["analog"]
    with np.load(logs / source.RUN / "dev" / f"{farm}_{split}.npz") as z:
        for key in ("issue", "turbines"):
            np.testing.assert_array_equal(ref[key], z[key])
        pred = z["v15" if model == "v15" else lock["strong"]][:, delay]
    np.testing.assert_array_equal(obj["time"], ref["issue"][rows])
    assert (ref["issue"][ids] + 5*HOUR <= obj["time"][:, None]).all()
    assert (ref["turbines"][ids] == ref["turbines"][rows, None]).all()
    y = ref["truth"].astype(float)
    raw = pred[rows, None] + (y - pred)[ids]
    obj.update(forecast=pred[rows] / rated, anchor=ref["anchor"][rows].astype(float) / rated,
               weather=data[5]["LUG"][rows, delay], state=(cells[rows, delay] // 15) % 3,
               spread=raw.std(axis=1) / rated)
    np.testing.assert_allclose(obj["y"], laws.summarize(y[rows, None], rated), rtol=0, atol=1e-12)
    np.testing.assert_allclose(obj["v17"], laws.summarize(raw, rated), rtol=0, atol=1e-12)
    np.testing.assert_allclose(obj["forecast"].mean(axis=1), obj["context"][:, 0], atol=1e-7)
    assert all(np.isfinite(v).all() for v in obj.values())
    return obj, raw


def split_rows(logs, roots, farm, group, delay, lock):
    model = "v15" if group == "early" else group
    before, members = read(logs, roots, farm, model, "V1", delay, lock)
    edge = lock["cutoff"]
    pivot = int(np.datetime64(MID[farm], "ns").astype(np.int64)) if group == "early" else edge
    ready = before["time"] + 5*HOUR
    train = verify.take(before, ready <= pivot)
    if group == "early":
        use = (before["time"] >= pivot) & (ready <= edge)
        test, raw = verify.take(before, use), members[use]
    else:
        assert len(train["time"]) == lock["params"][delay]["rows"]
        test, raw = read(logs, roots, farm, model, "V2", delay, lock)
    assert max(train["time"]) + 5*HOUR <= pivot <= min(test["time"])
    return train, test, raw


def run_one(logs, folder, roots, farm, group, delay, lock):
    train, test, raw = split_rows(logs, roots, farm, group, delay, lock)
    estimates, records = estimate(train, test, raw, lib.FARMS[farm][1])
    if group != "early":
        with np.load(logs / study.NAME / "v21" / f"{farm}_{group}_V2_{delay}.npz") as old:
            for name, tag, pair in (("v21", "v21", laws.SHAPE), ("c21", "control", laws.ENDS)):
                expected = study.static(test, pair, old[tag])
                np.testing.assert_allclose(estimates[name], expected, rtol=0, atol=1e-10)
    assert set(estimates) == set(MAIN).union(*COMPARISONS.values())
    assert all(np.isfinite(v).all() for v in estimates.values())
    filename = folder / f"{group}_{farm}_{delay}.npz"
    np.savez(filename, time=test["time"], rows=test["rows"], **estimates, **records)
    costs = {key: study.cost(test["y"], value) for key, value in estimates.items()}
    choices = np.bincount(records["choice"]+1, minlength=7) / len(raw)
    print("fit", group, farm, delay, len(train["time"]), len(raw), flush=True)
    return test["time"], costs, choices, records["amount"].mean()


def aggregate(parts):
    times = parts[0][0]
    for t, *_ in parts:
        np.testing.assert_array_equal(times, t)
    costs = {k: np.stack([part[1][k] for part in parts]) for k in parts[0][1]}
    avg = {key: v.mean(axis=0) for key, v in costs.items()}
    result = {}
    for name, refs in COMPARISONS.items():
        subset = {k: avg[k] for k in (name, *refs)}
        report = study.summarize(times, subset, name, refs)
        for ref in refs:
            delta = (costs[ref] - costs[name]).mean(axis=1)
            for j, key in enumerate(study.METRICS):
                report[ref][key]["delays"] = delta[:, j].tolist()
        result[name] = report
    result["seams"] = dict(frequency=np.mean([p[2] for p in parts], axis=0).tolist(),
                           mean_weight=float(np.mean([p[3] for p in parts])))
    return result


def run(logs, folder):
    roots, locks = inputs(logs)
    scores, decisions = {}, {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for group in ("v15", "strong", "early"):
            model = "v15" if group == "early" else group
            jobs = {farm: [pool.submit(run_one, logs, folder, roots, farm, group, d, lock)
                           for d in range(5)] for farm, lock in locks[model].items()}
            scores[group] = {}
            for farm, futures in jobs.items():
                section = aggregate([job.result() for job in futures])
                scores[group][farm] = section
                print("vs_v21", group, farm, [round(section[v]["v21"]["vs"]["mean"]*1e6, 2)
                                              for v in MAIN], flush=True)
            decisions[group] = {v: study.decisions({f:s[v] for f,s in scores[group].items()}, controls)
                                for v, controls in COMPARISONS.items()}
    return dict(scores=scores, decisions=decisions, sources=SOURCES,
                numpy=np.__version__, sklearn=sklearn.__version__)


def execute(name, function, scripts):
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, required=True)
    logs = parser.parse_args().logs.resolve(strict=True)
    destination = logs / ROOT / name
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="."+name) as tmp:
        folder = Path(tmp)
        result = function(logs, folder)
        print("seconds", round(time.monotonic()-start, 2), flush=True)
        result["files"] = {s:lib.digest(HERE / s) for s in scripts}
        source.write(folder / "results.json", result)
        source.write(folder / "sha256.json", {p.name:lib.digest(p) for p in sorted(folder.iterdir())})
        print("complete", name, lib.digest(folder / "sha256.json"), flush=True)
        folder.rename(destination)


if __name__ == "__main__":
    execute("rounds", run, ["PLAN.md", "dependence.py", "replay.py", "test_dependence.py"])
