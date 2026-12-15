"""Independent checks of the archived path selection, actions and paired scores."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "validation"))
import run as source
import audit as previous

assert Path(source.__file__).resolve() == HERE.parent / "validation" / "run.py"

lib = previous.lib
PINS = {"smoke": "1a42c85b8333f32fec3aea92e882c7300449e6c78401e8cf7f36decef4dfec07",
        "dev": "e569554925328d0f7bbc197e200ba3a892dd7b35276eda537abf42fcc787f360"}
RUN = "joint_v17_r1"
LAWS = ("joint", "product", "rank", "recent")
NAMES = (*LAWS, "marginal")
PAIRS = list(combinations(range(4), 2))


def near(a, b):
    np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)


def eligibility(ref, idx, recent):
    issue = ref["issue"]
    unit = ref["turbines"]
    active = np.zeros(len(issue), dtype=bool)
    for u in np.unique(unit):
        rows = np.where(unit == u)[0]
        rows = rows[issue[rows].argsort()]
        count = np.searchsorted(issue[rows], issue[rows] - 5 * lib.HOUR, side="right")
        use = count >= 48
        active[rows] = use
        np.testing.assert_array_equal(recent[rows[use]], rows[count[use, None] - np.arange(48, 0, -1)])
    assert (idx[~active] == -1).all() and (recent[~active] == -1).all()
    ids = idx[active]
    assert ids.min() >= 0 and (np.diff(np.sort(ids), axis=1) > 0).all()
    assert (issue[ids] + 5 * lib.HOUR <= issue[active, None]).all()
    assert (unit[ids] == unit[active, None]).all()
    return active


def check_neighbors(row, ids, ref, forecast, probs, state, rated):
    t = ref["issue"]
    u = ref["turbines"]
    history = np.flatnonzero((u == u[row]) & (t + 5 * lib.HOUR <= t[row]))
    current = ref["anchor"].astype(float) / rated
    level = forecast / rated
    change = np.diff(np.column_stack([current, level]), axis=1)
    score = ((current[history] - current[row]) / .2)**2
    for values, scale in ((level, .2), (change, .1), (probs[:, :, 2] - probs[:, :, 0], .5),
                          (probs[:, :, 1], .35)):
        score += np.mean(((values[history] - values[row]) / scale)**2, axis=1)
    for group in (1, 2):
        score += .5 * np.mean((state[history] == group) != (state[row] == group), axis=1)
    score += ((t[row] - t[history]) / lib.HOUR - 5) / 672
    np.testing.assert_array_equal(ids, history[np.lexsort((t[history], score))[:48]])


def validate_row(z, loc, law, samples, center, step, penalty, coupling):
    # Direct directional derivatives, with no assembly of the training graph.
    terms = [samples[:, j] for j in range(4)]
    for i, j in PAIRS:
        diff = np.subtract.outer(samples[:, j], samples[:, i]) if law == "product" else samples[:, j] - samples[:, i]
        terms.append(diff.ravel())
    if law != "marginal":
        near(z["root_" + law][loc], [np.sqrt(abs(r)).mean() for r in terms[4:]])
    grad = penalty * step
    directions = list(np.eye(4)) + [np.eye(4)[j] - np.eye(4)[i] for i, j in PAIRS]
    for k, (v, r) in enumerate(zip(directions, terms)):
        weight = 1 if k < 4 else coupling / 3
        slope = np.minimum(1, np.maximum(-1, 50 * r)).mean()
        grad += weight * v * ((step @ v) * 50 * np.mean(abs(r) < .02) - slope)
    lower = grad + np.where(step < -1e-10, -.04, .04)
    upper = grad + np.where(step > 1e-10, .04, -.04)
    assert ((lower >= -1e-7) | (center + step >= .04 - 1e-10)).all()
    assert ((upper <= 1e-7) | (center + step <= -.04 + 1e-10)).all()


def check_sample(arrays, p, ref, d, rated, probs, state, active, options):
    y = ref["truth"]
    v = p["v15"][:, d]
    r = (y - v) / rated
    for loc in np.linspace(0, active.sum() - 1, 5).astype(int):
        row = np.flatnonzero(active)[loc]
        ids = arrays["idx"][row]
        check_neighbors(row, ids, ref, v, probs, state, rated)
        near_paths = r[ids]
        last = r[arrays["last"][row]]
        ranked = np.empty_like(last)
        for j in range(4):
            ranked[np.argsort(last[:, j], kind="stable"), j] = np.sort(near_paths[:, j])
        center = (v[row] - p["direct"][row, d]) / rated
        for name, sample in zip(NAMES, [near_paths, near_paths, ranked, last, near_paths]):
            if name in ("joint", "recent") and "crps_" + name in arrays:
                expected = abs(sample - r[row]).mean() - .5 * abs(sample[:, None] - sample[None]).mean()
                near(arrays["crps_" + name][loc], expected)
            for key, i in options[name]:
                k, w = (20, 80, 320)[i // 2], (.5, 2.)[i % 2]
                validate_row(arrays, loc, name, sample, center, arrays[key][loc], k,
                             0 if name == "marginal" else w)


def score_check(table, losses, t):
    errors = []
    for name, value in losses.items():
        entry = table[name]
        diff = value - losses["joint"]
        gain = diff.mean(axis=(1, 2))
        day = t // (24 * lib.HOUR)
        origins, ids = np.unique(t, return_inverse=True)
        expected = dict(mean=gain.mean(), score=value.mean(), horizons=diff.mean(axis=(0, 1)),
                        delays=diff.mean(axis=(0, 2)),
                        quarters=[gain[np.isin(t, group)].mean() for group in np.array_split(origins, 4)])
        for key, group, width in (("d7", day - min(day), 7), ("d14", day - min(day), 14), ("t8", ids, 8)):
            expected[key] = lib.intervals(group, width, gain)
        if expected["d7"] is not None:
            expected["adjusted"] = source.adjusted(day - day.min(), gain)
        assert set(expected) == set(entry)
        for key, val in expected.items():
            if val is None:
                assert entry[key] is None
            else:
                errors.append(float(np.max(abs(np.asarray(val) - entry[key]))))
    assert max(errors) < 1e-8
    return max(errors)


def verify(logs, roots, mode, farm, report, lock):
    root = logs / RUN / mode
    old = logs / source.RUN / mode
    rated = lib.FARMS[farm][1]
    cutoff = int(np.datetime64(previous.EDGES[farm], "ns").astype(np.int64))
    for split in ("V1", "V2"):
        ref = source.reference(logs, farm, split, mode == "smoke")
        data, cells, _, _ = source.load_inputs(roots, ref, farm, split)
        t = ref["issue"]
        y = ref["truth"][:, None, :]
        with np.load(old / f"{farm}_{split}.npz") as z:
            for key in ("issue", "turbines"):
                np.testing.assert_array_equal(z[key], ref[key])
            p = {key: z[key] for key in ("direct", "v15", "refined", *previous.ARMS)}
        if split == "V1":
            eligible = t <= cutoff - 5 * lib.HOUR
            winner = min(previous.ARMS, key=lambda k: abs(p[k] - y)[eligible].mean())
            assert lock["cutoff"] == cutoff and lock["baseline"] == winner and lock["eligible"] == eligible.sum()
            options = {n: [(f"{n}_{i}", i) for i in range(6)] for n in NAMES}
        else:
            assert min(t) >= cutoff
            p["selected"] = p[winner]
            options = {n: [(n, choice["joint"])] for n in NAMES}
            for n in NAMES[1:]:
                options[n].append((n + "_tuned", choice[n]))
        stacked = {}
        for d in range(5):
            with np.load(root / f"{farm}_{split}_{d}.npz") as z:
                arrays = dict(z)
            valid = eligibility(ref, arrays["idx"], arrays["last"])
            if d:
                np.testing.assert_array_equal(valid, active)
            active = valid
            check_sample(arrays, p, ref, d, rated, data[5]["LUG"][:, d], (cells[:, d] // 15) % 3, active, options)
            for name, val in arrays.items():
                if name not in ("idx", "last"):
                    stacked.setdefault(name, []).append(val)
        for name, parts in stacked.items():
            if name.startswith(("root_", "crps_")):
                continue
            pred = p["v15"].copy()
            pred[active] += np.stack(parts, axis=1) * rated
            diff = (pred - p["direct"]) / rated
            assert abs(diff).max() <= .04 + 1e-10
            if name in ("projected", "discrete"):
                near(abs(diff[..., None] - np.r_[0., previous.STEPS]).min(axis=-1), 0)
            p[name] = pred
        if split == "V1":
            choice = {}
            assert lock["active"] == (eligible & active).sum()
            for n in NAMES:
                losses = [abs(p[k] - y)[eligible].mean() for k, _ in options[n]]
                near(losses, lock["mae"][n])
                choice[n] = int(np.argmin(losses))
            assert choice == lock["choices"]
            continue
        err = {name: val - y for name, val in p.items()}
        change = {name: abs(e[:, :, 1:] - e[:, :, :-1]) for name, e in err.items()}
        obs = np.stack([np.sqrt(abs(err["v15"][active, :, i] - err["v15"][active, :, j]) / rated)
                        for i, j in PAIRS], axis=-1)
        vs = {n: (np.stack(stacked["root_" + n], axis=1) - obs)**2 for n in LAWS}
        crps = {n: np.stack(stacked["crps_recent" if n == "recent" else "crps_joint"], axis=1)[..., None]
                for n in LAWS}
        scores = report["scores"][farm]
        assert scores["rows"] == len(t) and scores["active"] == active.sum()
        return dict(rows=len(t), supported=int(active.sum()), sampled_paths=50,
                    point=score_check(scores["point"], {k: abs(v) for k, v in err.items()}, t),
                    ramp=score_check(scores["ramp"], change, t),
                    vs=score_check(scores["vs"], vs, t[active]), crps=score_check(scores["crps"], crps, t[active]))


def main(logs):
    roots = source.archives(logs)
    record = dict(script=lib.digest(Path(__file__)), pins=PINS)
    for mode, pin in PINS.items():
        root = logs / RUN / mode
        lib.archive(root, pin)
        lib.archive(logs / source.RUN / mode, previous.PINS[mode])
        report = json.loads((root / "results.json").read_bytes())
        assert report["plan"] == lib.digest(HERE / "PLAN.md") and report["pin"] == previous.PINS[mode]
        assert report["git"] == ["c532daaa0eb156d1ebb984b06039938c50463ee6", False]
        lock = json.loads((root / "selection.json").read_bytes())
        record[mode] = {}
        for farm in lib.FARMS:
            record[mode][farm] = verify(logs, roots, mode, farm, report, lock[farm])
            print(mode, farm, record[mode][farm], flush=True)
        for metric, table in report["decisions"].items():
            for n, decision in table.items():
                rows = {f: s[metric][n] for f, s in report["scores"].items()}
                wins = [f for f, v in rows.items() if v["d7"][0] > 0 and v["t8"][0] > 0]
                avg = sum(v["mean"] for v in rows.values()) / 3
                threshold = .1 if metric in ("point", "ramp") else 0.
                passes = avg >= threshold and all(v["mean"] > 0 for v in rows.values()) and len(wins) >= 2
                near(decision["mean"], avg)
                assert decision["passed"] == passes and decision["wins"] == wins
    out = logs / RUN / "audit.json"
    source.write(out.with_suffix(".tmp"), record)
    out.with_suffix(".tmp").replace(out)
    print(lib.digest(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, required=True)
    main(parser.parse_args().logs)
