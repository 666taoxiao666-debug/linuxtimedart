"""Reconstruct sampled events and independently check all V18 online fits and scores."""
import argparse
import json
from pathlib import Path

import numpy as np

import audit_joint as joint

lib = joint.lib
HERE = Path(__file__).resolve().parent
PINS = dict(smoke="94a4c5e5dd065137bb94f43063774b9e14b6c6321cf8e49449869fd566ff4444",
            dev="b806d77b314956768e7b230a85e77ce1fb5fa6a7343ff6942882b3fe7436659e")


def check_samples(ref, p, samples, root, farm, limits):
    t, u = ref["issue"], ref["turbines"]
    truth = ref["truth"].astype(float)
    for d in range(5):
        with np.load(root / f"{farm}_V2_{d}.npz") as z:
            idx, last = z["idx"], z["last"]
        valid = joint.eligibility(ref, idx, last)
        np.testing.assert_array_equal(samples["issue"], t[valid])
        np.testing.assert_array_equal(samples["turbines"], u[valid])
        for loc in np.linspace(0, valid.sum() - 1, 9).astype(int):
            row = np.flatnonzero(valid)[loc]
            past = np.flatnonzero((u == u[row]) & (t <= t[row] - 5 * lib.HOUR))
            past = past[t[past].argsort()]
            spaced = past[np.linspace(0, len(past) - 1, 48).round().astype(int)]
            for name in ("joint", "strong"):
                pred = p[name][:, d]
                residual = truth - pred
                raw = pred[row] + residual[idx[row]]
                prefix = "" if name == "joint" else "strong_"
                laws = {name: raw, prefix + "common": np.sort(raw, axis=0)}
                if name == "joint":
                    for label, template in (("rank", last[row]), ("history", spaced)):
                        ordered = np.empty_like(raw)
                        for h in range(4):
                            ranks = residual[template, h].argsort(kind="stable")
                            ordered[ranks, h] = np.sort(raw[:, h])
                        laws[label] = ordered
                for k, bound in enumerate(limits):
                    for label, values in laws.items():
                        hits = (abs(values[:, 1:] - values[:, :-1]) >= bound).any(axis=1)
                        joint.near(samples[label][loc, d, k], hits.mean())
                    # Multiply transition matrices in reverse order.
                    count = np.ones(48, dtype=np.int64)
                    for j in (2, 1, 0):
                        count = (abs(np.subtract.outer(raw[:, j], raw[:, j + 1])) < bound) @ count
                    joint.near(samples[prefix + "product"][loc, d, k], 1 - count.sum() / 48**4)


def fit_check(values, truth, times):
    stamps, idx, count = np.unique(times, return_inverse=True, return_counts=True)
    error = 0.
    for name in ("joint", "rank", "history", "strong"):
        prefix = "strong_" if name == "strong" else ""
        weights = values["w_" + name]
        assert weights.min() >= 0 and np.max(weights.sum(axis=2)) <= 1 + 1e-12
        x = np.stack([values[prefix + s] - values[name] for s in ("product", "common")], axis=-1)
        target = truth[:, None, :] - values[name]
        data = np.concatenate([x, target[..., None]], axis=3)
        stats = x.transpose(0, 1, 3, 2) @ data
        total = np.zeros((len(count), 5, 2, 3))
        np.add.at(total, idx, stats)
        total /= 3 * count[:, None, None, None]
        votes = total.copy()
        state = np.zeros_like(total[0])
        cursor = 0
        for i, now in enumerate(stamps):
            if i:
                state *= 2.**((stamps[i - 1] - now) / (672 * lib.HOUR))
            while cursor < i and stamps[cursor] + 5 * lib.HOUR <= now:
                age = now - stamps[cursor] - 5 * lib.HOUR
                state += votes[cursor] * 2.**(-age / (672 * lib.HOUR))
                cursor += 1
            total[i] = state
        # At a constrained optimum the gradient has no descending feasible direction.
        a = total[idx, :, :, :2] + np.eye(2)
        b = total[idx, :, :, 2]
        gradient = (a @ weights[..., None])[..., 0] - b
        gap = (weights * gradient).sum(axis=2) - np.minimum(0., gradient.min(axis=2))
        error = max(error, float(abs(gap).max()))
        joint.near(values[name + "_cal"], values[name] + (x @ weights[..., None])[..., 0])
    assert error < 1e-8
    return error


def check_scores(report, data, truth, times):
    day = times // (24 * lib.HOUR)
    ids = np.unique(times, return_inverse=True)[1]
    errors = []
    for i, key in enumerate(("5", "10", "20")):
        obs = truth[:, i, None]
        joint.near(report[key]["rate"], obs.mean())
        for name, stats in report[key]["table"].items():
            prob = data[name][:, :, i]
            joint.near(stats["bias"], (prob - obs).mean())
            joint.near(stats["brier"], ((prob - obs)**2).mean())
            for base in ("joint", "joint_cal"):
                other = data[base][:, :, i]
                diff = ((prob - other) * (prob + other - 2 * obs)).mean(axis=1)
                comp = stats[base]
                joint.near(diff.mean(), comp["mean"])
                joint.near(comp["quarters"], [diff[np.isin(times, q)].mean()
                                              for q in np.array_split(np.unique(times), 4)])
                for label, group, window in (("d7", day - min(day), 7), ("d14", day - min(day), 14),
                                             ("t8", ids, 8)):
                    ci = lib.intervals(group, window, diff)
                    if ci is None:
                        assert comp[label] is None
                    else:
                        errors.append(float(abs(ci - comp[label]).max()))
                if comp["d7"] is not None:
                    joint.near(joint.source.adjusted(day - min(day), diff), comp["adjusted"])
    assert max(errors) < 1e-8
    return max(errors)


def main(logs):
    result = dict(script=lib.digest(Path(__file__)), pins=PINS)
    out = logs / joint.RUN / "risk"
    for mode, pin in PINS.items():
        old = logs / joint.source.RUN / mode
        root = logs / joint.RUN / mode
        lib.archive(old, joint.previous.PINS[mode])
        lib.archive(root, joint.PINS[mode])
        lib.archive(out / mode, pin)
        locks = json.loads((old / "selection.json").read_bytes())
        report = json.loads((out / mode / "results.json").read_bytes())
        assert report["script"] == lib.digest(HERE / "risk.py")
        assert report["plan"] == lib.digest(HERE / "RISK_PLAN.md") and report["pin"] == joint.PINS[mode]
        result[mode] = {}
        for f, (_, rated) in lib.FARMS.items():
            ref = joint.source.reference(logs, f, "V2", mode == "smoke")
            limits = np.array([rated / 20, rated / 10, rated / 5])
            with np.load(old / f"{f}_V2.npz") as z:
                pred = dict(joint=z["v15"], strong=z[locks[f]["model"]])
            with np.load(out / mode / f"{f}.npz") as z:
                data = dict(z)
            check_samples(ref, pred, data, root, f, limits)
            with np.load(root / f"{f}_V2_0.npz") as z:
                power = ref["truth"][z["idx"][:, 0] >= 0].astype(float)
            observed = (abs(power[:, 1:] - power[:, :-1])[:, :, None] >= limits).any(axis=1).astype(float)
            t = data["issue"]
            gap = fit_check(data, observed, t)
            diff = check_scores(report["scores"][f], data, observed, t)
            result[mode][f] = dict(sampled=45, rows=len(t), max_gap=gap, max_ci_error=diff)
            print(mode, f, result[mode][f], flush=True)
        for base, rows in report["outcomes"].items():
            for name, entry in rows.items():
                cells = {f: info["10"]["table"][name][base] for f, info in report["scores"].items()}
                pos = [f for f, item in cells.items() if item["d7"][0] > 0 and item["t8"][0] > 0]
                good = all(v["mean"] > 0 for v in cells.values()) and len(pos) >= 2
                assert pos == entry["wins"] and good == entry["passed"]
    joint.source.write(out / "audit.tmp", result)
    (out / "audit.tmp").replace(out / "audit.json")
    print(lib.digest(out / "audit.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, required=True)
    main(parser.parse_args().logs)
