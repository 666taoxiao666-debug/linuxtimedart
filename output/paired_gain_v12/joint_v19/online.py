"""V20. Refit the distribution weights as observations mature."""
import json
import time

import numpy as np

import study
from study import laws, lib, risk, paths

PIN = "1b9d964cdfa94f087b01c80905437ec7be40ce1fdf97ce0b5073eec2f23ae4f3"
SMOOTH = .1
HALF = 14 * 24


def history(times, grouped):
    ready = np.searchsorted(times, times - 5 * paths.HOUR, side="right")
    hours = (times-times[0]) / paths.HOUR
    shape = (len(times),) + (1,) * (grouped.ndim-1)
    increment = grouped * np.exp2((hours.reshape(shape) + 5) / HALF)
    prefix = np.concatenate([np.zeros_like(grouped[:1]), np.cumsum(increment, axis=0)])
    return prefix[ready] * np.exp2(-hours.reshape(shape) / HALF)


def weights(data, pair, prior):
    times, ids, grouped = study.origin_stats(data["time"], study.row_votes(data, pair))
    sums = history(times, grouped)
    coef = risk.solve(sums[:, :, :2] + SMOOTH * np.eye(2), sums[:, :, 2] + SMOOTH * prior)
    return coef[ids]


def forecast(data, selected, pair, key):
    w = weights(data, pair, np.asarray(selected[key]))
    return {key: w}


def check():
    rng = np.random.default_rng(187)
    t = np.repeat(np.arange(75), 2)*paths.HOUR
    data = {k: rng.uniform(size=(len(t), 9)) for k in ["v17", "y", *laws.SHAPE]}
    data["time"] = t
    w = np.array([.2, .3])
    before = weights(data, laws.SHAPE, w)
    data["y"][50:] += 5
    after = weights(data, laws.SHAPE, w)
    np.testing.assert_array_equal(before[:60], after[:60])
    np.testing.assert_allclose(before[:10], np.tile(w, (10, 1)))
    assert np.all(before >= 0) and np.all(before.sum(axis=1) <= 1)
    print("maturity and feasible weights passed", flush=True)


def get_data(file):
    with np.load(file) as z:
        return {key:z[key] for key in ("time", "context", "y", *laws.POOL, *laws.SHAPE, *laws.ENDS)}


def replay(logs, folder, version="v20", make=forecast, extra=()):
    start = time.monotonic()
    root = logs / study.NAME / "v19"
    lib.archive(root, PIN)
    selection = json.loads((root / "selection.json").read_bytes())
    scores = {}
    controls = (*laws.POOL, "locked", "control", "v19", *extra)
    for m, lock in selection.items():
        scores[m] = {}
        for farm, params in lock.items():
            parts = []
            diagnostics = []
            for d, selected in enumerate(params["params"]):
                stem = f"{farm}_{m}_V2_{d}.npz"
                data = get_data(root / stem)
                t = data["time"]
                if parts:
                    np.testing.assert_array_equal(t, times)
                times = t
                costs = study.evaluate(data, selected)
                costs["locked"] = costs[params["winner"]]
                arrays = {}
                for key, pair in (("shape", laws.SHAPE), ("ends", laws.ENDS)):
                    arrays.update(make(data, selected, pair, key))
                    name = version if key == "shape" else "control"
                    pred = study.static(data, pair, arrays[key])
                    costs[name] = study.cost(data["y"], pred)
                for name in extra:
                    costs[name] = study.cost(data["y"], study.static(data, laws.SHAPE, arrays[name]))
                assert all(np.all(w >= 0) and np.all(w.sum(axis=1) <= 1+1e-10) for w in arrays.values())
                np.savez(folder / stem, **arrays)
                diagnostics.append([arrays["shape"][np.isin(times, g)].mean(axis=0)
                                    for g in np.array_split(np.unique(times), 4)])
                parts.append(costs)
            losses = {n:np.mean([c[n] for c in parts], axis=0) for n in parts[0]}
            result = study.summarize(times, losses, version, controls)
            result["average_weights"] = np.mean(diagnostics, axis=0).tolist()
            scores[m][farm] = result
            print(version, m, farm, result["v17"]["vs"]["mean"], flush=True)
    return dict(scores=scores, decisions={m:study.decisions(scores[m], controls) for m in scores},
                elapsed=time.monotonic()-start, source=PIN)


if __name__ == "__main__":
    check()
    study.execute("v20", replay, ["V20.md", "online.py", "study.py", "laws.py"])
