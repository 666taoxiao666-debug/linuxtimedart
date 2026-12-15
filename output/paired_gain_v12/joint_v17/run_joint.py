"""V17 online development replay against pinned V15 and strong controls."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import scipy
import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "validation"))
import run as baseline
import audit as paired

lib = baseline.lib
RUN = "joint_v17_r1"


def load(logs, mode, farm, split, roots):
    ref = baseline.reference(logs, farm, split, mode == "smoke")
    archive = logs / baseline.RUN / mode
    lock = json.loads((archive / "selection.json").read_bytes())[farm]
    with np.load(archive / f"{farm}_{split}.npz") as z:
        for key in ("issue", "turbines"):
            np.testing.assert_array_equal(z[key], ref[key])
        pred = {key: z[key] for key in ("direct", "v15", "refined", *paired.ARMS)}
    if split == "V1":
        assert baseline.choose(ref, pred, lock["cutoff"]) == lock
    else:
        assert ref["issue"].min() >= lock["cutoff"]
    pred["selected"] = pred[lock["model"]]
    data, cells, _, _ = baseline.load_inputs(roots, ref, farm, split)
    np.testing.assert_array_equal(data[12]["v15"], pred["v15"])
    np.testing.assert_array_equal(data[4]["direct"], pred["direct"])
    return ref, pred, data[5]["LUG"], (cells // 15) % 3, lock


def fit(farm, split, d, ref, pred, weather, state, choices, work):
    rated = lib.FARMS[farm][1]
    v15 = pred["v15"][:, d]
    center = (v15 - pred["direct"][:, d]) / rated
    assert np.max(abs(center)) <= .04000000001
    inputs = paths.features(ref["anchor"].astype(float) / rated, v15 / rated,
                            weather[:, d], state[:, d])
    output = paths.evaluate(ref["issue"], ref["turbines"], inputs,
                            (ref["truth"] - v15) / rated, center, choices)
    for value in output.values():
        lib.check(np.isfinite(value).all(), "nonfinite output")
    np.savez(work / f"{farm}_{split}_{d}.npz", **output)
    return int((output["idx"][:, 0] >= 0).sum())


def read(work, farm, split):
    arrays = {}
    for d in range(5):
        with np.load(work / f"{farm}_{split}_{d}.npz") as z:
            for name in z.files:
                if name == "last":
                    continue
                value = z[name][:, 0] >= 0 if name == "idx" else z[name]
                arrays.setdefault(name, []).append(value)
    arrays = {key: np.stack(items, axis=1) for key, items in arrays.items()}
    active = arrays.pop("idx")
    assert (active == active[:, :1]).all()
    return active[:, 0], arrays


def select(ref, pred, active, arrays, rated, lock):
    eligible = ref["issue"] + 5 * lib.HOUR <= lock["cutoff"]
    mae, choices = {}, {}
    for name in paths.MODELS:
        scores = []
        for i in range(len(paths.PARAMS)):
            forecast = pred["v15"].copy()
            forecast[active] += rated * arrays[f"{name}_{i}"]
            scores.append(float(abs(forecast[eligible] - ref["truth"][eligible, None, :]).mean()))
        choices[name] = int(np.argmin(scores))
        mae[name] = scores
    return dict(eligible=int(eligible.sum()), active=int((active & eligible).sum()),
                baseline=lock["model"], cutoff=lock["cutoff"], choices=choices, mae=mae)


def compare(issue, values):
    origins = np.unique(issue)
    stats = {}
    for name, loss in values.items():
        diff = loss - values["joint"]
        per_row = diff.mean(axis=(1, 2))
        entry = paired.intervals(issue, per_row)
        entry.update(score=float(loss.mean()), horizons=diff.mean(axis=(0, 1)).tolist(),
                     delays=diff.mean(axis=(0, 2)).tolist(),
                     quarters=[float(per_row[np.isin(issue, group)].mean())
                               for group in np.array_split(origins, 4)])
        stats[name] = entry
    return stats


def score(ref, pred, active, arrays, rated):
    power = pred.copy()
    for name, step in arrays.items():
        if name.startswith(("root_", "crps_")):
            continue
        yhat = pred["v15"].copy()
        yhat[active] += rated * step
        lib.check(abs(yhat - pred["direct"]).max() <= .04 * rated + 1e-7, "action box")
        power[name] = yhat
    issue = ref["issue"]
    errors = {k: p - ref["truth"][:, None, :] for k, p in power.items()}
    point = compare(issue, {k: abs(e) for k, e in errors.items()})
    ramp = compare(issue, {k: abs(np.diff(e, axis=2)) for k, e in errors.items()})
    target = np.sqrt(abs(errors["v15"][active] @ paths.EDGE.T) / rated)
    vs = compare(issue[active], {k: (arrays["root_" + k] - target)**2 for k in paths.LAWS})
    shared = arrays["crps_joint"]
    crps = compare(issue[active], {k: (arrays["crps_recent"] if k == "recent" else shared)[..., None]
                                   for k in paths.LAWS})
    step = arrays["joint"] * rated
    return dict(point=point, ramp=ramp, vs=vs, crps=crps, rows=len(issue), active=int(active.sum()),
                origins=len(np.unique(issue)), retained=float((step == 0).mean()),
                magnitude=float(abs(step).mean()))


def decide(scores):
    outcomes = {}
    for metric in ("point", "ramp", "vs", "crps"):
        results = {}
        for name in next(iter(scores.values()))[metric]:
            if name == "joint":
                continue
            rows = {f: s[metric][name] for f, s in scores.items()}
            wins = [f for f, s in rows.items() if min(s["d7"][0], s["t8"][0]) > 0]
            mean = float(np.mean([s["mean"] for s in rows.values()]))
            passes = len(wins) >= 2 and min(s["mean"] for s in rows.values()) > 0
            if metric in ("point", "ramp"):
                passes = passes and mean >= .1
            results[name] = dict(mean=mean, wins=wins, passed=passes)
        outcomes[metric] = results
    return outcomes


def run(logs, work, mode):
    start = time.monotonic()
    git = baseline.prior.source.git_identity()
    lib.check(git[0] and not git[1], "dirty worktree")
    roots = baseline.archives(logs)
    lib.archive(logs / baseline.RUN / mode, paired.PINS[mode])
    selection, scores = {}, {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for split in ("V1", "V2"):
            for farm, (_, rated) in lib.FARMS.items():
                ref, pred, weather, state, lock = load(logs, mode, farm, split, roots)
                choices = selection[farm]["choices"] if split == "V2" else None
                jobs = [pool.submit(fit, farm, split, d, ref, pred, weather, state, choices, work)
                        for d in range(5)]
                counts = [job.result() for job in jobs]
                active, arrays = read(work, farm, split)
                assert counts == [active.sum()] * 5
                if split == "V1":
                    selection[farm] = select(ref, pred, active, arrays, rated, lock)
                    print(farm, "choice", selection[farm]["choices"], flush=True)
                else:
                    scores[farm] = score(ref, pred, active, arrays, rated)
                    print(farm, "MAE", scores[farm]["point"]["joint"]["score"], flush=True)
                print(mode, split, farm, counts[0], round(time.monotonic() - start, 2), flush=True)
            if split == "V1":
                baseline.write(work / "selection.json", selection)
                print("V1 locked", lib.digest(work / "selection.json"), flush=True)
    decisions = decide(scores) if mode == "dev" else {}
    result = dict(git=git, pin=paired.PINS[mode], plan=lib.digest(HERE / "PLAN.md"), mode=mode,
                  numpy=np.__version__, scipy=scipy.__version__, params=paths.PARAMS, scores=scores,
                  decisions=decisions, seconds=time.monotonic() - start)
    baseline.write(work / "results.json", result)
    baseline.write(work / "sha256.json", {p.name: lib.digest(p) for p in sorted(work.iterdir())})
    print(mode, "finished", lib.digest(work / "sha256.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "dev"), required=True)
    args = parser.parse_args()
    logs = args.logs.resolve(strict=True)
    dest = logs / RUN / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".run-") as tmp:
        run(logs, Path(tmp), args.mode)
        Path(tmp).rename(dest)
