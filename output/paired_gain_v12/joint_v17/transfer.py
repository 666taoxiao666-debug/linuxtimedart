"""Cross-backbone sensitivity on observed power paths, with no extra fitting."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path

import numpy as np
import paths
import audit_joint as audit
import audit_risk
import risk

lib = audit.lib
HERE = Path(__file__).resolve().parent


def power_law(observed, scenarios, independent, bound):
    means = []
    for i, j in audit.PAIRS:
        a, b = scenarios[:, :, i], scenarios[:, :, j]
        if independent:
            chunks = []
            for k in range(0, len(a), 256):
                delta = a[k:k + 256, :, None] - b[k:k + 256, None, :]
                chunks.append(np.sqrt(abs(delta)).mean(axis=(1, 2)))
            means.append(np.concatenate(chunks))
        else:
            means.append(np.sqrt(abs(a - b)).mean(axis=1))
    if independent:
        prob = risk.independent(scenarios, [bound])[:, 0]
    else:
        prob = risk.event(scenarios, [bound])[..., 0].mean(axis=1)
    target = np.sqrt(abs(observed @ paths.EDGE.T))
    score = ((target - np.column_stack(means))**2).mean(axis=1) / (10 * bound)
    return prob, score


def delay(root, farm, d, ref, forecast, probs, state):
    rated = lib.FARMS[farm][1]
    y = ref["truth"].astype(float)
    with np.load(root / "dev" / f"{farm}_V2_{d}.npz") as z:
        ids, recent, step = z["idx"], z["last"], z["joint"]
    active = audit.eligibility(ref, ids, recent)
    results = {}
    target = risk.event(y[active], [rated * .1])[:, 0]
    for model, pred in forecast.items():
        x = paths.features(ref["anchor"].astype(float) / rated, pred / rated, probs, state)
        idx, last = paths.neighbors(ref["issue"], ref["turbines"], x)
        np.testing.assert_array_equal(last, recent)
        if model == "v15":
            np.testing.assert_array_equal(ids, idx)
        else:
            for row in np.flatnonzero(active)[::500]:
                audit.check_neighbors(row, idx[row], ref, pred, probs, state, rated)
        residual = y - pred
        sample = residual[idx[active]]
        ranked = paths.reorder(sample, residual[last[active]])
        np.testing.assert_array_equal(np.sort(sample, axis=1), np.sort(ranked, axis=1))
        with np.load(root / "risk/dev" / f"{farm}.npz") as z:
            for law in ("joint", "rank", "product"):
                values = ranked if law == "rank" else sample
                prob, vs = power_law(y[active], pred[active, None] + values, law == "product", rated * .1)
                if model == "v15":
                    audit.near(prob, z[law][:, d, 1])
                results[model + "_" + law] = np.column_stack([vs, (prob - target)**2])
    move = np.zeros_like(y)
    move[active] = step * rated
    err = y - forecast["v15"]
    aligned = err * move > 0
    right = abs(move) * aligned
    wrong = abs(move) * ~aligned
    excess = 2 * np.maximum(0, abs(move) - abs(err)) * aligned
    net = abs(err) - abs(err - move)
    audit.near(net, right - wrong - excess)
    return results, np.stack([right, wrong, excess, net]).mean(axis=1)


def summarize(results, times, metric):
    costs = {k: np.mean([s[0][k][:, metric] for s in results], axis=0) for k in results[0][0]}
    diffs = {}
    for m in ("strong", "v15"):
        for k in ("product", "rank"):
            diffs[m + "_" + k] = costs[m + "_" + k] - costs[m + "_joint"]
    diffs["rank_increment"] = diffs["v15_rank"] - diffs["strong_rank"]
    diffs["strong_minus_v15"] = costs["strong_joint"] - costs["v15_joint"]
    stats = {key: audit.previous.intervals(times, gap) for key, gap in diffs.items()}
    ids = np.unique(times, return_inverse=True)[1]
    days = times // (24 * lib.HOUR)
    for name, values in stats.items():
        audit.near(values["d7"], lib.intervals(days - days.min(), 7, diffs[name]))
        audit.near(values["t8"], lib.intervals(ids, 8, diffs[name]))
    return dict(scores={k: float(v.mean()) for k, v in costs.items()}, paired=stats)


def main(logs):
    root = logs / audit.RUN
    base = logs / audit.source.RUN / "dev"
    lib.archive(base, audit.previous.PINS["dev"])
    lib.archive(root / "dev", audit.PINS["dev"])
    lib.archive(root / "risk/dev", audit_risk.PINS["dev"])
    roots = audit.source.archives(logs)
    locks = json.loads((base / "selection.json").read_bytes())
    old = json.loads((root / "dev/results.json").read_bytes())
    records = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for farm in lib.FARMS:
            ref = audit.source.reference(logs, farm, "V2", False)
            data, cells, _, _ = audit.source.load_inputs(roots, ref, farm, "V2")
            with np.load(base / f"{farm}_V2.npz") as z:
                for key in ("issue", "turbines"):
                    np.testing.assert_array_equal(z[key], ref[key])
                v15, strong = z["v15"], z[locks[farm]["model"]]
            jobs = []
            for d in range(5):
                jobs.append(pool.submit(delay, root, farm, d, ref, dict(v15=v15[:, d], strong=strong[:, d]),
                                        data[5]["LUG"][:, d], (cells[:, d] // 15) % 3))
            values = [job.result() for job in jobs]
            with np.load(root / "risk/dev" / f"{farm}.npz") as z:
                t = z["issue"]
            gain = np.mean([v[1] for v in values], axis=0)
            audit.near(gain[-1], old["scores"][farm]["point"]["v15"]["horizons"])
            rec = dict(vs=summarize(values, t, 0), brier=summarize(values, t, 1),
                       decomposition=dict(zip(("right", "wrong", "excess", "net"), gain.tolist())))
            records[farm] = rec
            print(farm, gain.mean(axis=1), flush=True)
            for k in ("vs", "brier"):
                print(k, rec[k]["scores"], flush=True)
                for key, pair in rec[k]["paired"].items():
                    print(key, *["%.7g" % n for n in (pair["mean"], pair["d7"][0], pair["t8"][0])])
    decisions = {}
    for m in ("vs", "brier"):
        decisions[m] = {}
        for k in next(iter(records.values()))[m]["paired"]:
            stats = {f: v[m]["paired"][k] for f, v in records.items()}
            wins = [f for f, p in stats.items() if min(p["d7"][0], p["t8"][0]) > 0]
            passed = len(wins) >= 2 and min(p["mean"] for p in stats.values()) > 0
            decisions[m][k] = dict(wins=wins, passed=passed)
    report = dict(script=lib.digest(Path(__file__)), plan=lib.digest(HERE / "TRANSFER_PLAN.md"),
                  joint=audit.PINS["dev"], risk=audit_risk.PINS["dev"], farms=records, decisions=decisions)
    audit.source.write(root / "transfer.tmp", report)
    (root / "transfer.tmp").replace(root / "transfer.json")
    print(lib.digest(root / "transfer.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, required=True)
    main(parser.parse_args().logs)
