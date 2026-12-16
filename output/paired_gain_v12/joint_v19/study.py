"""Shared scoring and V1 lock. Predictions are exact moments of whole-path mixtures."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import tempfile
from pathlib import Path
import time
import numpy as np
import scipy

import laws
from laws import audit, lib, paths, risk, HERE

NAME = "joint_v19_r1"
BACKBONES = ("v15", "strong")
LOSS = np.r_[np.full(6, 1/6), np.full(3, .1/3)]
METRICS = ("vs", "b5", "b10", "b20")


def row_votes(data, ends):
    start = data["v17"]
    left, right = ends
    design = np.stack([data[left] - start, data[right] - start], axis=2)
    response = np.concatenate([design, (data["y"] - start)[..., None]], axis=2)
    return (design.transpose(0, 2, 1) * LOSS) @ response


def origin_stats(t, votes):
    times, inverse, count = np.unique(t, return_inverse=True, return_counts=True)
    grouped = np.zeros((len(times), *votes.shape[1:]))
    np.add.at(grouped, inverse, votes)
    grouped /= count.reshape((len(count),) + (1,) * (votes.ndim - 1))
    return times, inverse, grouped


def fit(t, data, ends):
    stats = origin_stats(t, row_votes(data, ends))[2].sum(axis=0)
    return risk.solve(stats[None, :, :2] + .1 * np.eye(2), stats[None, :, 2])[0]


def static(data, pair, weights):
    return laws.mix(data["v17"], data[pair[0]], data[pair[1]], np.array(weights))


def cost(y, moments):
    squared = (moments - y)**2
    return np.column_stack([squared[:, :6].mean(axis=1), squared[:, 6:]])


def learn(t, data, cutoff):
    take = t + 5 * paths.HOUR <= cutoff
    train = {k: v[take] for k, v in data.items()}
    shape = fit(t[take], train, laws.SHAPE)
    ends = fit(t[take], train, laws.ENDS)
    vs = {name: float(cost(train["y"], train[name])[:, 0].mean()) for name in laws.POOL}
    return dict(rows=int(take.sum()), vs=vs, shape=shape.tolist(), ends=ends.tolist())


def summarize(t, losses, main, controls):
    target = losses[main]
    windows = np.array_split(np.unique(t), 4)
    result = {"dates": [[str(np.datetime64(int(a), "ns"))[:10] for a in (w[0], w[-1])] for w in windows],
              "rows": len(t), "origins": len(np.unique(t)),
              "scores": {k: dict(zip(METRICS, v.mean(axis=0).tolist())) for k, v in losses.items()}}
    for key in controls:
        diff = losses[key] - target
        table = {}
        for j, metric in enumerate(METRICS):
            delta = diff[:, j]
            entry = audit.previous.intervals(t, delta)
            entry["quarters"] = [float(delta[np.isin(t, part)].mean()) for part in windows]
            table[metric] = entry
        result[key] = table
    return result


def decisions(scores, controls):
    output = {}
    for key in controls:
        output[key] = {}
        for metric in ("vs", "b10"):
            items = {f: s[key][metric] for f, s in scores.items()}
            wins = [f for f, v in items.items() if min(v["d7"][0], v["t8"][0]) > 0]
            stable = [f for f, v in items.items()
                      if v["quarters"][-1] > 0 and sum(q > 0 for q in v["quarters"]) >= 3]
            passed = len(wins) >= 2 and all(v["mean"] > 0 for v in items.values())
            output[key][metric] = dict(wins=wins, stable=stable, passed=passed, robust=passed and len(stable) >= 2)
    return output


def evaluate(data, lock):
    estimates = {n: data[n] for n in laws.POOL}
    estimates["v19"] = static(data, laws.SHAPE, lock["shape"])
    estimates["control"] = static(data, laws.ENDS, lock["ends"])
    return {n: cost(data["y"], v) for n, v in estimates.items()}


def arm(logs, folder, split, farm, d, model, ref, pred, weather, state, cutoff, lock):
    saved = logs / audit.RUN / "dev" / f"{farm}_{split}_{d}.npz"
    rated = lib.FARMS[farm][1]
    data = laws.build(ref, pred, weather, state, rated, saved, model == "v15")
    assert all(np.isfinite(value).all() for value in data.values())
    t = ref["issue"][data["rows"]]
    data["time"] = t
    np.savez(folder / f"{farm}_{model}_{split}_{d}.npz", **data)
    if split == "V1":
        return learn(t, data, cutoff)
    assert t.min() >= cutoff
    return t, evaluate(data, lock)


def replay(logs, folder):
    start = time.monotonic()
    base = logs / audit.source.RUN / "dev"
    lib.archive(base, audit.previous.PINS["dev"])
    lib.archive(logs / audit.RUN / "dev", audit.PINS["dev"])
    roots = audit.source.archives(logs)
    old = json.loads((base / "selection.json").read_bytes())
    selected, scores = ({k: {} for k in BACKBONES} for _ in range(2))
    controls = (*laws.POOL, "locked", "control")
    with ProcessPoolExecutor(max_workers=10) as pool:
        for split in ("V1", "V2"):
            for f in lib.FARMS:
                ref = audit.source.reference(logs, f, split, False)
                inputs, cells, _, _ = audit.source.load_inputs(roots, ref, f, split)
                with np.load(base / f"{f}_{split}.npz") as z:
                    for key in ("issue", "turbines"):
                        np.testing.assert_array_equal(z[key], ref[key])
                    pred = dict(v15=z["v15"], strong=z[old[f]["model"]])
                jobs = {}
                for m in BACKBONES:
                    for d in range(5):
                        lock = selected[m][f]["params"][d] if split == "V2" else None
                        jobs[m, d] = pool.submit(arm, logs, folder, split, f, d, m, ref, pred[m][:, d],
                                                inputs[5]["LUG"][:, d], (cells[:, d] // 15) % 3,
                                                old[f]["cutoff"], lock)
                for m in BACKBONES:
                    parts = [jobs[m, d].result() for d in range(5)]
                    if split == "V1":
                        mean = {n: float(np.mean([v["vs"][n] for v in parts])) for n in laws.POOL}
                        selected[m][f] = dict(params=parts, winner=min(mean, key=mean.get), vs=mean,
                                               cutoff=old[f]["cutoff"], strong=old[f]["model"])
                        print(split, f, m, selected[m][f]["winner"], parts[0]["rows"], flush=True)
                    else:
                        times = parts[0][0]
                        for t, _ in parts:
                            np.testing.assert_array_equal(t, times)
                        costs = {n: np.mean([v[n] for _, v in parts], axis=0) for n in parts[0][1]}
                        costs["locked"] = costs[selected[m][f]["winner"]]
                        scores[m][f] = summarize(times, costs, "v19", controls)
                        print(split, f, m, len(times), scores[m][f]["v17"]["vs"]["mean"], flush=True)
            if split == "V1":
                audit.source.write(folder / "selection.json", selected)
                selected = json.loads((folder / "selection.json").read_bytes())
                print("locked", lib.digest(folder / "selection.json"), flush=True)
    return dict(scores=scores, decisions={m: decisions(scores[m], controls) for m in BACKBONES},
                elapsed=time.monotonic()-start, joint=audit.PINS["dev"], strong=audit.previous.PINS["dev"],
                numpy=np.__version__, scipy=scipy.__version__)


def save(folder, result, files):
    result["files"] = {file: lib.digest(HERE / file) for file in files}
    audit.source.write(folder / "results.json", result)
    audit.source.write(folder / "sha256.json", {p.name: lib.digest(p) for p in sorted(folder.iterdir())})
    print("complete", folder.parent.name, lib.digest(folder / "sha256.json"), flush=True)


def execute(name, run, files):
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, required=True)
    logs = parser.parse_args().logs.resolve(strict=True)
    destination = logs / NAME / name
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="." + name) as tmp:
        root = Path(tmp)
        result = run(logs, root)
        save(root, result, files)
        root.rename(destination)


if __name__ == "__main__":
    execute("v19", replay, ["laws.py", "study.py", "PLAN.md"])
