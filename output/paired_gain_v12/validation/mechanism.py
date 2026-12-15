"""Post hoc mechanism checks with V1-locked continuous families and amplitude cutoffs.

Use the same full V2 predictions for all contrasts. The trajectory interaction is
the change in V15's advantage caused by enabling these features in BOTH models.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np

import run
import audit
import controls

lib = run.lib
old = run.model
THRESHOLDS = np.array([0, 1, 2, 4, 8, 16]) / 400


def changes(folder, farm, split, ref):
    with np.load(folder / f"{farm}_{split}.npz") as z:
        for key in ("issue", "turbines"):
            np.testing.assert_array_equal(z[key], ref[key])
        return {key: z[key] for key in z.files if key not in ("issue", "turbines", "confidence")}


def static_gate(pred, threshold, rated):
    move = pred["v15_force"] - pred["direct"]
    keep = abs(move).round(8) > round(threshold * rated, 8)
    return np.where(keep, pred["v15_force"], pred["direct"])


def calibrate(ref, p, rated, edge):
    valid = ref["issue"] <= edge - 5 * lib.HOUR
    truth = ref["truth"][valid, None, :]
    maes = [float(abs(static_gate(p, x, rated)[valid] - truth).mean()) for x in THRESHOLDS]
    winner = int(np.argmin(maes))
    return dict(fraction=float(THRESHOLDS[winner]), costs=maes, rows=int(valid.sum()))


def continuous(x, err, prior, hours, rows, chosen):
    if chosen.startswith("tree"):
        pred, _ = controls.tree_controls(x, err, prior, rows, hours)
        result = pred[..., int(chosen.endswith("_offset"))]
    else:
        # The extra responses in linear_controls have no effect on the first four columns.
        output = controls.linear_controls(x, err, prior, np.zeros((*err.shape, 10)), rows, hours)
        result = output[..., controls.POOL.index(chosen)]
    if chosen.endswith("_offset"):
        result = result + prior
    return result.clip(-.04, .04)


def refit(farm, rated, roots, ref, p, selected):
    data, cells, _, scores = run.load_inputs(roots, ref, farm, "V2")
    base = data[4]["direct"]
    hours = (np.unique(ref["issue"]) - ref["issue"].min()) / lib.HOUR
    rows = old.blocks(ref["issue"])
    no_path = np.empty_like(base)
    steps = old.ACTIONS * rated
    for d in range(5):
        prior = old.choose(scores[:, d], steps)[0] / rated
        rates = scores[:, d] / abs(steps)
        x, widths = old.design(ref, base[:, d], data[4]["LUG"][:, d], (cells[:, d] // 15) % 3,
                               {k: v[:, d] for k, v in data[5].items()}, rates, rated)
        assert widths == [11, 19, 46]
        full = np.concatenate([x, rates[..., 2:8], prior[..., None] / .04], axis=-1)
        err = (ref["truth"] - base[:, d]) / rated
        replay = base[:, d] + rated * continuous(full, err, prior, hours, rows, selected)
        np.testing.assert_array_equal(replay, p[selected][:, d])
        reduced = np.delete(full, [23, 24], axis=-1)
        no_path[:, d] = base[:, d] + rated * continuous(reduced, err, prior, hours, rows, selected)
        print(farm, d, selected, "full replay matched, reduced fitted", flush=True)
    return no_path


def summarize(ref, p, rated, selected, removed, threshold):
    truth = ref["truth"][:, None, :]
    force = p["v15_force"]
    base = p["direct"]
    full = p["v15"]
    threshold_power = static_gate(p, threshold, rated)
    continuous_path = abs(removed - truth) - abs(p[selected] - truth)
    policy_path = abs(p["no_path"] - truth) - abs(full - truth)
    switched = abs(force - truth) - abs(base - truth)
    skip = full == base
    # This decomposition conditions on the realized V2 action mix. It is descriptive only.
    groups = np.rint((force - base) / rated * 400).astype(int)
    np.testing.assert_allclose(groups * rated / 400 + base, force, atol=1e-8, rtol=0)
    expected = np.zeros_like(base)
    for step in np.unique(groups):
        mask = groups == step
        expected[mask] = skip[mask].mean()
    within = (skip.astype(float) - expected) * switched
    contrasts = dict(continuous_path=continuous_path, policy_path=policy_path,
                     interaction=policy_path - continuous_path,
                     gate_vs_static=abs(threshold_power - truth) - abs(full - truth),
                     gate_vs_skip_smallest=abs(static_gate(p, 1/400, rated) - truth) - abs(full - truth))
    result = {key: audit.intervals(ref["issue"], delta.mean(axis=(1, 2)))
              for key, delta in contrasts.items()}
    for key, delta in contrasts.items():
        ci = lib.intervals(np.unique(ref["issue"], return_inverse=True)[1], 8, delta.mean(axis=(1, 2)))
        np.testing.assert_allclose(ci, result[key]["t8"], rtol=0, atol=1e-8)
    result.update(within_signed_size=float(within.mean()), skip=float(skip.mean()),
                  static_skip=float((threshold_power == base).mean()), static_mae=float(abs(threshold_power-truth).mean()),
                  removed_mae=float(abs(removed - truth).mean()))
    return result


def replay(logs, roots, folder, work, farm, choice, gate):
    ref = run.reference(logs, farm, "V2", False)
    p = changes(folder, farm, "V2", ref)
    rated = lib.FARMS[farm][1]
    removed = refit(farm, rated, roots, ref, p, choice)
    np.savez(work / f"{farm}.npz", issue=ref["issue"], turbines=ref["turbines"], reduced=removed)
    return summarize(ref, p, rated, choice, removed, gate["fraction"])


def run_all(logs):
    folder = logs / run.RUN / "dev"
    lib.archive(folder, audit.PINS["dev"])
    roots = run.archives(logs)
    choices = json.loads((folder / "selection.json").read_bytes())
    gates = {}
    for farm, (_, rated) in lib.FARMS.items():
        ref = run.reference(logs, farm, "V1", False)
        gates[farm] = calibrate(ref, changes(folder, farm, "V1", ref), rated, choices[farm]["cutoff"])
    out = folder.parent / "mechanism"
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".check-") as tmp:
        work = Path(tmp)
        run.write(work / "gates.json", gates)
        with ProcessPoolExecutor(max_workers=3) as pool:
            jobs = {f: pool.submit(replay, logs, roots, folder, work, f, choices[f]["model"], gates[f])
                    for f in lib.FARMS}
            metrics = {k: task.result() for k, task in jobs.items()}
        run.write(work / "results.json", dict(data=audit.PINS["dev"], source=lib.digest(Path(__file__)),
                                              audit=lib.digest(Path(audit.__file__)), farms=metrics))
        run.write(work / "sha256.json", {p.name: lib.digest(p) for p in sorted(work.iterdir())})
        work.rename(out)
    print("complete", lib.digest(out / "sha256.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, required=True)
    run_all(parser.parse_args().logs)
