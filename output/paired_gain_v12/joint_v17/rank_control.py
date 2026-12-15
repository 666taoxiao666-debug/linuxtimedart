"""Post hoc SimSchaake-style control with exactly matched analog dates and margins.

Compare historical observed-power ranks with forecast-error ranks, holding the
forecast backbone, origin, delay, turbine, 48 dates and marginal values fixed.
Use the same VS/Brier gate as transfer.py. Reference: Schefzik (2016),
A Similarity-Based Implementation of the Schaake Shuffle, MWR-D-15-0227.1.
"""
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import transfer
import audit_joint as audit
import paths

lib = audit.lib
PIN = "091d70a065992f6c40bbefc4991f42cc55a2a5dc985dbdd428ee78099d62f7b7"


def matched(ref, forecasts, probs, state, rated, saved):
    y = ref["truth"].astype(float)
    limit = rated / 10
    results = {}
    for name, pred in forecasts.items():
        x = paths.features(ref["anchor"].astype(float) / rated, pred / rated, probs, state)
        ids, recent = paths.neighbors(ref["issue"], ref["turbines"], x)
        mask = audit.eligibility(ref, ids, recent)
        with np.load(saved) as z:
            np.testing.assert_array_equal(recent, z["last"])
            if name == "v15":
                np.testing.assert_array_equal(ids, z["idx"])
        idx = ids[mask]
        # All candidate rows use the same set of 48 available past dates.
        scenarios = pred[mask, None] + (y - pred)[idx]
        observed = y[idx]
        alternative = paths.reorder(scenarios, observed)
        np.testing.assert_array_equal(np.sort(scenarios, axis=1), np.sort(alternative, axis=1))
        for h in range(4):
            order = np.argsort(observed[:, :, h], kind="stable")
            check = np.take_along_axis(alternative[:, :, h], order, axis=1)
            np.testing.assert_array_equal(check, np.sort(scenarios[:, :, h], axis=1))
        truth = y[mask]
        event = abs(np.diff(truth, axis=1)).max(axis=1) >= limit
        for key, sample in (("residual", scenarios), ("observed", alternative)):
            prob, vs = transfer.power_law(truth, sample, False, limit)
            expected = np.zeros(len(truth))
            for i, j in audit.PAIRS:
                forecast = np.sqrt(abs(sample[:, :, i] - sample[:, :, j]) / rated).mean(axis=1)
                expected += (forecast - np.sqrt(abs(truth[:, i] - truth[:, j]) / rated))**2 / 6
            audit.near(vs, expected)
            audit.near(prob, (abs(np.diff(sample, axis=2)) >= limit).any(axis=2).mean(axis=1))
            results[name + "_" + key] = np.column_stack([vs, (prob - event)**2])
    return results


def main(logs):
    root = logs / audit.RUN
    assert lib.digest(root / "transfer.json") == PIN
    previous = json.loads((root / "transfer.json").read_bytes())["farms"]
    base = logs / audit.source.RUN / "dev"
    lib.archive(base, audit.previous.PINS["dev"])
    lib.archive(root / "dev", audit.PINS["dev"])
    roots = audit.source.archives(logs)
    locks = json.loads((base / "selection.json").read_bytes())
    results = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for f, (_, rated) in lib.FARMS.items():
            ref = audit.source.reference(logs, f, "V2", False)
            data, cells, _, _ = audit.source.load_inputs(roots, ref, f, "V2")
            with np.load(base / f"{f}_V2.npz") as z:
                for k in ("issue", "turbines"):
                    np.testing.assert_array_equal(z[k], ref[k])
                pred = dict(v15=z["v15"], strong=z[locks[f]["model"]])
            tasks = []
            for d in range(5):
                forecasts = {n: p[:, d] for n, p in pred.items()}
                tasks.append(pool.submit(matched, ref, forecasts, data[5]["LUG"][:, d],
                                         (cells[:, d] // 15) % 3, rated, root / "dev" / f"{f}_V2_{d}.npz"))
            parts = [job.result() for job in tasks]
            with np.load(root / "dev" / f"{f}_V2_0.npz") as z:
                t = ref["issue"][z["idx"][:, 0] >= 0]
            scores = {k: np.mean([part[k] for part in parts], axis=0) for k in parts[0]}
            results[f] = {}
            for model in pred:
                for j, metric in enumerate(("vs", "brier")):
                    current = scores[model + "_residual"][:, j]
                    control = scores[model + "_observed"][:, j]
                    audit.near(current.mean(), previous[f][metric]["scores"][model + "_joint"])
                    diff = control - current
                    item = audit.previous.intervals(t, diff)
                    item.update(residual=float(current.mean()), observed=float(control.mean()))
                    ids = np.unique(t, return_inverse=True)[1]
                    days = t // (24 * lib.HOUR)
                    audit.near(item["d7"], lib.intervals(days - days.min(), 7, diff))
                    audit.near(item["t8"], lib.intervals(ids, 8, diff))
                    results[f][model + "_" + metric] = item
                    print(f, model, metric, item["mean"], item["d7"], item["t8"], flush=True)
    decisions = {}
    for key in next(iter(results.values())):
        wins = [f for f, s in results.items() if min(s[key]["d7"][0], s[key]["t8"][0]) > 0]
        passes = len(wins) >= 2 and all(s[key]["mean"] > 0 for s in results.values())
        decisions[key] = dict(wins=wins, passed=passes)
    report = dict(script=lib.digest(Path(__file__)), transfer=PIN, scores=results, decisions=decisions)
    audit.source.write(root / "rank_control.tmp", report)
    (root / "rank_control.tmp").replace(root / "rank_control.json")
    print(lib.digest(root / "rank_control.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, required=True)
    main(parser.parse_args().logs)
