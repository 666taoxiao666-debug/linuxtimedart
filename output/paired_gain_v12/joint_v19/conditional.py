"""V21. Kernel calibration of path-deformation weights using forecast power."""
import json
import time
import numpy as np

import online
from online import study, lib, laws, paths, risk

PIN20 = "840df6f80101a3b6768ffb84c1ead164f1b1c788f9f9890605205c2f0c57d1ca"


def membership(data):
    level = data["context"][:, 0]
    low = np.clip((.2 - level) / .1, 0, 1)
    high = np.clip((level - .8) / .1, 0, 1)
    return np.column_stack([low, 1-low-high, high])


def kernel(data, pair):
    votes = study.row_votes(data, pair)
    values = membership(data)[:, :, None, None] * votes[:, None, :, :]
    return study.origin_stats(data["time"], values)


def solve(votes, center=0.):
    matrix = votes[:, :, :2] + online.SMOOTH * np.eye(2)
    rhs = votes[:, :, 2] + online.SMOOTH * center
    return risk.solve(matrix, rhs)


def update(fit, current, pair, original):
    prior = kernel(fit, pair)[2].sum(axis=0)
    state = membership(current)
    prior_weight = solve(np.einsum("ir,rjk->ijk", state, prior))
    times, ids, stats = kernel(current, pair)
    past = online.history(times, stats)
    local = np.einsum("ir,irjk->ijk", state, past[ids])
    same = past.sum(axis=1)[ids]
    return dict(full=solve(local, prior_weight), global_prior=solve(local, original),
                global_feedback=solve(same, prior_weight), pooled=solve(same, original))


def run(logs, folder):
    start = time.monotonic()
    root = logs / study.NAME
    lib.archive(root / "v19", online.PIN)
    lib.archive(root / "v20", PIN20)
    selected = json.loads((root / "v19/selection.json").read_bytes())
    controls = (*laws.POOL, "locked", "control", "v19", "v20", "global_prior", "global_feedback")
    scores = {}
    for m, farms in selected.items():
        scores[m] = {}
        for f, lock in farms.items():
            items, groups, weights = [], [], []
            for d, params in enumerate(lock["params"]):
                fit = online.get_data(root / "v19" / f"{f}_{m}_V1_{d}.npz")
                keep = fit["time"] <= lock["cutoff"] - 5 * paths.HOUR
                fit = {k:v[keep] for k, v in fit.items()}
                assert keep.sum() == params["rows"]
                name = f"{f}_{m}_V2_{d}.npz"
                data = online.get_data(root / "v19" / name)
                t = data["time"]
                if items:
                    np.testing.assert_array_equal(times, t)
                times = t
                assert min(t) >= lock["cutoff"]
                costs = study.evaluate(data, params)
                costs["locked"] = costs[lock["winner"]]
                all_weights = {}
                with np.load(root / "v20" / name) as old:
                    for pair, key in ((laws.SHAPE,"shape"), (laws.ENDS,"ends")):
                        estimates = update(fit, data, pair, np.array(params[key]))
                        np.testing.assert_allclose(estimates["pooled"], old[key], atol=1e-10, rtol=0)
                        if key == "shape":
                            targets = dict(v21="full", v20="pooled", global_prior="global_prior",
                                           global_feedback="global_feedback")
                        else:
                            targets = dict(control="full")
                        for label, arm in targets.items():
                            w = estimates[arm]
                            assert w.min() >= 0 and w.sum(axis=1).max() <= 1+1e-10
                            all_weights[label] = w
                            pred = study.static(data, pair, w)
                            costs[label] = study.cost(data["y"], pred)
                np.savez(folder / name, **all_weights)
                groups.append(data["context"][:, 0] < .15)
                weights.append(all_weights["v21"])
                items.append(costs)
            whole = {n:np.stack([c[n] for c in items]) for n in items[0]}
            avg = {k:v.mean(axis=0) for k, v in whole.items()}
            result = study.summarize(times, avg, "v21", controls)
            result["strata"] = {}
            for key, mask in (("low", np.array(groups)), ("other", ~np.array(groups))):
                result["strata"][key] = dict(fraction=float(mask.mean()),
                    weights=np.array(weights)[mask].mean(axis=0).tolist(),
                    gains={k:(whole["v17"] - whole[k])[mask].mean(axis=0).tolist() for k in ("v20","v21")})
            scores[m][f] = result
            print(m, f, result["v17"]["vs"]["mean"], flush=True)
    return dict(scores=scores, decisions={m:study.decisions(scores[m],controls) for m in scores},
                elapsed=time.monotonic()-start, v19=online.PIN, v20=PIN20)


def check():
    rng = np.random.default_rng(200)
    data = {k:rng.random((80,9)) for k in ("y","v17","tight","wide","context")}
    data["time"] = np.arange(80) * paths.HOUR
    train = {k:v.copy() for k,v in data.items()}
    prior = np.array([.5,.1])
    before = update(train, data, laws.SHAPE, prior)
    data["y"][35:] -= 1
    data["context"][40:] = .4
    after = update(train, data, laws.SHAPE, prior)
    for label in before:
        np.testing.assert_allclose(before[label][:40], after[label][:40], atol=1e-12, rtol=0)
    print("conditional future perturbation passed", flush=True)


if __name__ == "__main__":
    check()
    study.execute("v21", run, ["conditional.py","V21.md","study.py","online.py","laws.py"])
