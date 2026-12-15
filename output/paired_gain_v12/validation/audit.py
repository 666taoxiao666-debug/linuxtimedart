"""Independent V1/V2 replay, score checks and post hoc matched policy diagnostics."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts import audit_paired_gain_v2 as lib
from scripts import audit_paired_gain_v12 as old
from scripts import latency_voi_step1_lib as data

PINS = {"dev": "cd8950eee323529bfb17460db2148e2262e41914547f20c7327e3d24788f6497",
        "smoke": "95a862f5498b8095677c19aee330de377359e37ff4fe05cb56c4629acd83e45d"}
ARMS = ("ridge", "ridge_offset", "median", "median_offset", "tree", "tree_offset")
STEPS = np.array([1, -1, 2, -2, 4, -4, 8, -8, 16, -16]) / 400
EDGES = {"HoT": "2023-10-01", "Kelmarsh": "2021-07-01", "Penmanshiel": "2020-07-01"}


def intervals(issue, delta):
    days = issue // (24 * lib.HOUR)
    ids = np.unique(issue, return_inverse=True)[1]
    values = np.column_stack([delta, np.ones(len(delta))])
    result = {"mean": float(delta.mean())}
    for key, bins, width in (("d7", days - min(days), 7), ("t8", ids, 8), ("d14", days - min(days), 14)):
        length = int(max(bins)) + 1
        if length < 2 * width:
            result[key] = None
            continue
        sums = data.block_sums(values, bins, length, width, 2000, 2024)
        valid = sums[:, 1] > 0
        draws = sums[valid, 0] / sums[valid, 1]
        result[key] = np.quantile(draws, [.025, .975]).tolist()
        if key == "d7":
            result["adjusted"] = np.quantile(draws, [.025 / 3, 1 - .025 / 3]).tolist()
    return result


def check_scores(ref, preds, scores):
    y = ref["truth"][:, None, :]
    issue = ref["issue"]
    diffs = []
    for key, item in scores.items():
        err = preds[key] - y
        cost = abs(err) - abs(preds["v15"] - y)
        gap = cost.mean(axis=(1, 2))
        check = intervals(issue, gap)
        check.update(mae=abs(err).mean(), rmse=np.sqrt(np.mean(err**2)), zero=(preds[key] == preds["direct"]).mean(),
                     bias=err.mean(), horizons=cost.mean(axis=(0, 1)), delays=cost.mean(axis=(0, 2)),
                     quarters=[gap[np.isin(issue, v)].mean() for v in np.array_split(np.unique(issue), 4)])
        for label, value in item.items():
            if value is None:
                lib.check(check.get(label) is None, label)
            else:
                diffs.append(float(np.max(abs(np.asarray(value) - check[label]))))
    lib.check(max(diffs) < 1e-8, "scoring")
    return max(diffs)


def candidates(score, steps):
    best = np.argmax(np.concatenate([np.zeros_like(score[..., :1]), score], axis=-1).round(10), axis=-1)
    return np.r_[0., steps][best], steps[score.round(10).argmax(axis=-1)]


def controls(x, rates, actual, steps, ids, starts, count, hours, remove):
    if remove:
        x = np.concatenate([x[..., :23], x[..., 25:]], axis=2)
    combined = np.concatenate([x, actual - rates], axis=2)
    votes = np.einsum("ijk,ijl->ikl", x, combined)
    per_time = np.add.reduceat(votes[np.argsort(ids, kind="stable")], starts, axis=0) / (4 * count[:, None, None])
    stats = old.prefix(hours, per_time, 672)
    gram = stats[..., :-10] + 16 * np.eye(x.shape[-1])
    beta = np.linalg.solve(gram, stats[..., -10:])
    raw = np.einsum("ijk,ikl->ijl", x, beta[ids])
    signed = (raw * np.sign(steps)).mean(axis=-1, keepdims=True)
    paired = (raw[..., ::2].mean(axis=-1), raw[..., 1::2].mean(axis=-1))
    models = {"v15": raw, "shared": signed * np.sign(steps),
              "two_sides": np.stack(paired, axis=-1)[..., np.arange(10) % 2]}
    outputs = {}
    for name, delta in models.items():
        score = (rates + delta.clip(-.16, .16)).clip(-1., 1.) * abs(steps)
        outputs[name], outputs[name + "_force"] = candidates(score, steps)
    return outputs


def check_trees(x, err, offset, pred, ids, hours, counts, rated):
    import lightgbm as lgb
    updates = []
    for i, hour in enumerate(hours):
        if hour - hours[0] >= 5 and (not updates or hour - hours[updates[-1]] >= 48):
            updates.append(i)
    for i in sorted({updates[0], updates[len(updates) // 2], updates[-1]}):
        obs = ids.argsort(kind="stable")
        idx = obs[hours[ids[obs]] + 5 <= hours[i]]
        group = ids == i
        ages = hours[i] - hours[ids[idx]] - 5
        weights = np.repeat(np.exp2(-ages / 672) / (4 * counts[ids[idx]]), 4)
        weights /= weights.mean()
        for name, start in (("tree", np.zeros_like(offset)), ("tree_offset", offset)):
            inputs = x[idx].reshape(-1, x.shape[2])
            labels = (err[idx] - start[idx]).ravel()
            model = lgb.LGBMRegressor(n_estimators=40, num_leaves=7, learning_rate=.06,
                                     min_child_samples=50, objective="quantile", alpha=.5,
                                     random_state=2024, deterministic=True, n_jobs=1,
                                     force_col_wise=True, verbosity=-1)
            model.fit(inputs, labels, sample_weight=weights)
            estimate = model.booster_.predict(x[group].reshape(-1, x.shape[2]), num_threads=1)
            reconstructed = (estimate.reshape(-1, 4) + start[group]).clip(-.04, .04)
            np.testing.assert_allclose(pred[name][group], reconstructed * rated, atol=1e-7, rtol=0)
    return len(updates) * 2


def check_linear(x, err, offset, actual, pred, ids, hours, counts, rated):
    # Accumulate un-discounted sufficient statistics with an absolute time scale.
    order = np.argsort(ids, kind="stable")
    groups = np.split(order, counts.cumsum()[:-1])
    dim = x.shape[2]
    gram = np.zeros((dim, dim))
    rhs = np.zeros((dim, 14))
    errors = []
    old_count = 0
    for hour, group in zip(hours, groups):
        ready = int(np.searchsorted(hours, hour - 5, side="right"))
        for j in range(old_count, ready):
            batch = groups[j]
            weight = np.exp2((hours[j] + 5) / 672)
            features = x[batch].reshape(-1, dim)
            pair = np.column_stack([err[batch].ravel(), (err[batch] - offset[batch]).ravel()])
            center = features @ np.linalg.solve(gram + 16 * weight * np.eye(dim), rhs[:, 2:4])
            response = np.column_stack([pair, center + np.sign(pair - center) / 10,
                                        actual[batch].reshape(-1, 10)])
            gram += (features.T @ features) * (weight / len(features))
            rhs += (features.T @ response) * (weight / len(features))
        old_count = ready
        coef = np.linalg.solve(gram + 16 * np.exp2(hour / 672) * np.eye(dim), rhs)
        result = x[group] @ coef
        for j, name in enumerate(ARMS[:4]):
            movement = result[..., j] + (offset[group] if j % 2 else 0.)
            errors.append(abs(movement.clip(-.04, .04) * rated - pred[name][group]).max())
        steps = STEPS * rated
        choice = candidates(result[..., 4:].clip(-1, 1) * abs(steps), steps)[0]
        errors.append(abs(choice - pred["direct_gain"][group]).max())
    lib.check(max(errors) < 1e-7, "online fits")
    return float(max(errors))

def validate(logs, mode, farm):
    folder = logs / "v15_equal_info_v1" / mode
    choice = json.loads((folder / "selection.json").read_bytes())[farm]
    report = json.loads((folder / "results.json").read_bytes())
    rated = lib.FARMS[farm][1]
    steps = STEPS * rated
    stats = {}
    cutoff = np.datetime64(EDGES[farm], "ns").astype(np.int64)
    for split in ("V1", "V2"):
        name = f"{farm}_{split}.npz"
        keys = logs / "X2/x2_91d4d20/a/A/keys"
        ref = lib.references(ROOT, keys, farm, split, mode == "smoke")
        with np.load(folder / name) as z:
            for k in ("issue", "turbines"):
                np.testing.assert_array_equal(ref[k], z[k])
            p = {k: z[k] for k in z.files if k not in ("issue", "turbines", "confidence")}
        issue = ref["issue"]
        unique, ids, counts = np.unique(issue, return_inverse=True, return_counts=True)
        hours = (unique - unique[0]) / lib.HOUR
        starts = np.r_[0, counts.cumsum()[:-1]]
        roots = {k: logs / f"paired_gain_v{k}/dev" for k in (4, 5, 7, 11)}
        roots[12] = logs / "paired_gain_v12_r1/dev"
        def read(version, names):
            with np.load(roots[version] / farm / f"{split}.npz") as z:
                mask = np.isin(z["issue"], unique)
                for k in ("issue", "turbines"):
                    np.testing.assert_array_equal(ref[k], z[k][mask])
                return {k: z[k][mask] for k in names}
        for key, arr in {**read(4, ["direct", "LUG"]), **read(12, ["v11", "v12", "v15", "v15_force"])}.items():
            np.testing.assert_array_equal(arr, p[key])
        cells = read(7, ["cells"])["cells"].astype(int)
        with np.load(roots[7] / farm / "policy.npz") as z:
            sign = np.sign(z["forced"])[cells]
        raw = read(11, ["utility"])["utility"]
        opposite = read(12, ["reverse"])["reverse"]
        temp = json.loads((roots[5] / "results.json").read_bytes())["farms"][farm]["temperatures"]
        probs = {}
        for k, arr in read(5, ["L", "LU", "LG", "LUG"]).items():
            unscaled = arr.astype(float) ** (1 / np.array(temp[k])[:, None])
            assert unscaled.shape == (len(issue), 5, 4, 3)
            probs[k] = unscaled / unscaled.sum(axis=-1, keepdims=True)
            np.testing.assert_allclose(probs[k].sum(axis=-1), 1., atol=1e-12, rtol=0)
        base = p["direct"]
        truth = ref["truth"][:, None, :]
        if split == "V1":
            keep = issue <= cutoff - 5 * lib.HOUR
            scores = {k: float(abs(p[k] - truth)[keep].mean()) for k in ARMS}
            winner = min(scores, key=scores.get)
            rate = float((base[keep] == p["v15"][keep]).mean())
            threshold = float(np.percentile(abs(p[winner][keep] - base[keep]), 100 * rate))
            assert choice["model"] == winner and choice["eligible"] == keep.sum() and choice["cutoff"] == cutoff
            for k in scores:
                np.testing.assert_allclose(scores[k], choice["mae"][k], atol=1e-9, rtol=0)
            np.testing.assert_allclose([threshold, rate], [choice["threshold"], choice["rate"]], atol=1e-9)
        else:
            assert issue.min() >= cutoff
            p["selected"] = p[winner]
            diff = p[winner] - base
            grid = np.r_[0., steps]
            p["projected"] = base + grid[np.argmin(abs(diff[..., None] - grid).round(10), axis=-1)]
            p["deadband"] = np.where(abs(diff) > threshold, p[winner], base)
            stats["max_score_diff"] = check_scores(ref, p, report["scores"][farm])
        prefix_error = []
        fits = 0
        ablations = {}
        for d in range(5):
            same = np.sign(steps) == sign[:, d, :, None]
            rates = np.where(same, raw[:, d].repeat(2, axis=2), opposite[:, d].repeat(2, axis=2)) / abs(steps)
            err = ref["truth"] - base[:, d]
            actual = 2 * (err[..., None] / steps).clip(0, 1) - 1
            x = old.design(ref, base[:, d], p["LUG"][:, d], cells[:, d],
                           {k: v[:, d] for k, v in probs.items()}, rates, rated)
            offset = candidates(rates * abs(steps), steps)[0] / rated
            movement = {k: v[:, d] - base[:, d] for k, v in p.items()}
            full = np.concatenate([x, rates[..., 2:-2], offset[..., None] / .04], axis=-1)
            prefix_error.append(check_linear(full, err/rated, offset, actual, movement, ids, hours, counts, rated))
            fits += check_trees(full, err/rated, offset, movement, ids, hours, counts, rated)
            for reduced in (False, True):
                group = controls(x, rates, actual, steps, ids, starts, counts, hours, reduced)
                for key, act in group.items():
                    label = "no_path" if key == "v15" and reduced else key
                    if reduced and key != "v15":
                        label = key + "_no_path"
                    if label in movement:
                        np.testing.assert_allclose(act, movement[label], rtol=0, atol=1e-7)
                    if label not in ablations:
                        ablations[label] = np.empty_like(base)
                    ablations[label][:, d] = base[:, d] + act
        assert fits == report["runs"][split][farm]["fits"]
        stats[split] = dict(fits=fits, max_prefix_error=max(prefix_error), selected=winner)
        if split == "V2":
            def compare(a, b):
                delta = abs(a - truth) - abs(b - truth)
                return intervals(issue, delta.mean(axis=(1, 2)))
            for k in ("shared", "two_sides", "v15"):
                other = "no_path" if k == "v15" else k + "_no_path"
                stats[k] = dict(path=compare(ablations[other], ablations[k]),
                                zero=compare(ablations[k + "_force"], ablations[k]),
                                vs_selected=compare(p["selected"], ablations[k]))
            stats["projection_over_continuous"] = compare(p["selected"], p["projected"])
            stats["without_zero_vs_selected"] = compare(p["selected"], p["v15_force"])
            stats["subsets"] = {}
            accept = p["v15"] != base
            for label, mask in (("active", accept), ("skip", ~accept)):
                benefit = abs(p["selected"] - truth) - abs(p["v15"] - truth)
                stats["subsets"][label] = dict(fraction=float(mask.mean()), gain=float((benefit * mask).mean()))
        print(mode, farm, split, "checked", flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, required=True)
    args = parser.parse_args()
    logs = args.logs
    root = logs / "v15_equal_info_v1"
    old_root = logs / "paired_gain_v12_r1/dev"
    lib.archive(old_root, "4064d6ade7aa9b0d134fa0abde6d3694f7206dcc8c863d89e31a192301d40631")
    inputs = json.loads((old_root / "results.json").read_bytes())["inputs"]
    for v in (4, 5, 7, 11):
        lib.archive(logs / f"paired_gain_v{v}/dev", inputs[str(v)]["sha256"])
    audited = {"script": lib.digest(Path(__file__)), "pins": PINS}
    for mode in ("smoke", "dev"):
        lib.archive(root / mode, PINS[mode])
        report = json.loads((root / mode / "results.json").read_bytes())
        assert report["git"] == ["8fbd58c5bb843de597fb3ec53429c5643bdb619d", False]
        with ProcessPoolExecutor(max_workers=3) as workers:
            jobs = {farm: workers.submit(validate, logs, mode, farm) for farm in lib.FARMS}
            audited[mode] = {farm: task.result() for farm, task in jobs.items()}
        for key, decision in report["decisions"].items():
            cells = {f: row[key] for f, row in report["scores"].items()}
            wins = [f for f, v in cells.items() if v["d7"][0] > 0 and v["t8"][0] > 0]
            avg = sum(v["mean"] for v in cells.values()) / 3
            good = all(v["mean"] > 0 for v in cells.values()) and len(wins) > 1 and avg >= .1
            assert decision["passed"] == good and decision["positive"] == wins
            assert abs(avg - decision["mean"]) < 1e-9
    tmp = root / "audit.tmp"
    tmp.write_text(json.dumps(audited, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(root / "audit.json")
    print("verified", lib.digest(root / "audit.json"), flush=True)


if __name__ == "__main__":
    main()
