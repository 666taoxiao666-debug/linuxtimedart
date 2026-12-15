"""Reproduce the V15 development forecasts and evaluate the locked continuous controls."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from scripts import audit_paired_gain_v2 as lib
from scripts import paired_gain_v12 as model
from scripts import run_paired_gain_v9 as prior
import controls

PIN = "4064d6ade7aa9b0d134fa0abde6d3694f7206dcc8c863d89e31a192301d40631"
RUN = "v15_equal_info_v1"
PRIMARY = ("selected", "shared", "projected")


def write(file, obj):
    file.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def archives(logs):
    root = logs / "paired_gain_v12_r1/dev"
    lib.archive(root, PIN)
    report = json.loads((root / "results.json").read_bytes())
    lib.check(report["protocol"] == prior.source.PROTOCOL_SHA256, "Protocol")
    prior.data.lock_protocol(prior.source.PROTOCOL, report["protocol"], report["protocol"])
    roots = {12: root}
    for i in (4, 5, 7, 11):
        roots[i] = logs / f"paired_gain_v{i}/dev"
        lib.archive(roots[i], report["inputs"][str(i)]["sha256"])
    return roots


def reference(logs, farm, split, smoke):
    keys = logs / "X2/x2_91d4d20/a/A/keys"
    registry = json.loads((ROOT / "output/x2/x2_0f24875/a/A/registry.json").read_bytes())
    name = f"{farm}_{split}.npz"
    lib.check(lib.digest(keys / name) == registry["A/keys/" + name], "X2 key file")
    ref = lib.references(ROOT, keys, farm, split, smoke)
    np.testing.assert_array_equal(prior.data.availability(ref["times"])[:, -1],
                                  ref["issue"] + 5 * lib.HOUR)
    return ref


def load_inputs(roots, ref, farm, split):
    columns = {4: ["direct", "LUG"], 5: ["L", "LU", "LG", "LUG"], 7: ["cells"],
               11: ["utility"], 12: ["v11", "v12", "v15", "v15_force", "reverse"]}
    data = {}
    for version, fields in columns.items():
        with np.load(roots[version] / farm / f"{split}.npz") as z:
            mask = np.isin(z["issue"], ref["issue"])
            for k in ("issue", "turbines"):
                np.testing.assert_array_equal(z[k][mask], ref[k])
            data[version] = {k: z[k][mask].astype(float) for k in fields}
    temperature = json.loads((roots[5] / "results.json").read_bytes())["farms"][farm]["temperatures"]
    for key, p in data[5].items():
        raw = p ** (1 / np.array(temperature[key])[:, None])
        data[5][key] = raw / raw.sum(axis=-1, keepdims=True)
    with np.load(roots[7] / farm / "policy.npz") as z:
        cells = data[7]["cells"].astype(int)
        direction = np.sign(z["forced"])[cells]
    base = data[4]["direct"]
    left = data[11]["utility"]
    right = data[12]["reverse"]
    pos = np.where(direction[..., None] > 0, left, right)
    neg = np.where(direction[..., None] < 0, left, right)
    surface = np.stack([pos, neg], axis=-1).reshape(*base.shape, 10)
    return data, cells, direction, surface


def run_farm(logs, roots, out, farm, split, smoke):
    start = time.monotonic()
    rated = lib.FARMS[farm][1]
    ref = reference(logs, farm, split, smoke)
    data, cells, sign, scores = load_inputs(roots, ref, farm, split)
    base = data[4]["direct"]
    power = {**data[4], "v11": data[12]["v11"], "v12": data[12]["v12"]}
    confidence = np.empty_like(base)
    count = 0
    for d in range(5):
        offset = model.choose(scores[:, d], model.ACTIONS * rated)[0]
        np.testing.assert_array_equal(base[:, d] + offset, power["v12"][:, d])
        rates = scores[:, d] / abs(model.ACTIONS * rated)
        x, widths = model.design(ref, base[:, d], power["LUG"][:, d], (cells[:, d] // 15) % 3,
                                 {k: v[:, d] for k, v in data[5].items()}, rates, rated)
        lib.check(widths == [11, 19, 46] and np.isfinite(x).all(), "feature contract")
        pred, confidence[:, d], fits = controls.evaluate(
            ref["issue"], x, ref["truth"] - base[:, d], rates, sign[:, d], rated)
        count += fits
        for name, movement in pred.items():
            if name not in power:
                power[name] = np.empty_like(base)
            power[name][:, d] = base[:, d] + movement
        for key in ("v15", "v15_force"):
            np.testing.assert_array_equal(power[key][:, d], data[12][key][:, d])
        print(split, farm, "delay", 6 + 3 * d, "tree fits", count, flush=True)
    lib.check(all(np.isfinite(v).all() for v in power.values()), "nonfinite prediction")
    np.savez(out / f"{farm}_{split}.npz", issue=ref["issue"], turbines=ref["turbines"],
             confidence=confidence, **power)
    return dict(seconds=time.monotonic() - start, fits=count)


def choose(ref, pred, cutoff):
    eligible = ref["issue"] + 5 * lib.HOUR <= cutoff
    y = ref["truth"][eligible, None, :]
    errors = {name: float(abs(pred[name][eligible] - y).mean()) for name in controls.POOL}
    best = min(errors, key=errors.get)
    rate = float((pred["v15"][eligible] == pred["direct"][eligible]).mean())
    threshold = float(np.quantile(abs(pred[best][eligible] - pred["direct"][eligible]), rate))
    return dict(model=best, mae=errors, rate=rate, threshold=threshold,
                cutoff=int(cutoff), eligible=int(eligible.sum()))


def extra(pred, choice, rated):
    selected = pred[choice["model"]]
    base = pred["direct"]
    delta = selected - base
    return dict(selected=selected, projected=base + controls.project(delta, rated),
                deadband=np.where(abs(delta) <= choice["threshold"], base, selected))


def adjusted(days, delta):
    n = int(days.max()) + 1
    if n < 14:
        return None
    rng = np.random.default_rng(2024)
    totals = np.column_stack([np.bincount(days, weights=delta), np.bincount(days)])
    q, r = divmod(n, 7)
    start = rng.integers(n, size=(2000, q))
    sample = sum(totals[(start + k) % n].sum(axis=1) for k in range(7))
    if r:
        start = rng.integers(n, size=2000)
        sample += sum(totals[(start + k) % n] for k in range(r))
    ok = sample[:, 1] > 0
    return np.quantile(sample[ok, 0] / sample[ok, 1], [.025 / 3, 1 - .025 / 3]).tolist()


def score(ref, power):
    issue = ref["issue"]
    days = (issue // (24 * lib.HOUR))
    days -= days.min()
    origins, seq = np.unique(issue, return_inverse=True)
    y = ref["truth"][:, None, :]
    main = abs(power["v15"] - y)
    result = {}
    for name, p in power.items():
        err = p - y
        change = p - power["direct"]
        delta = abs(err) - main
        gap = delta.mean(axis=(1, 2))
        item = dict(mae=float(abs(err).mean()), rmse=float(np.sqrt((err**2).mean())),
                    bias=float(err.mean()), zero=float((change == 0).mean()),
                    mean=float(gap.mean()), horizons=delta.mean(axis=(0, 1)).tolist(),
                    delays=delta.mean(axis=(0, 2)).tolist(),
                    quarters=[float(gap[np.isin(issue, group)].mean()) for group in np.array_split(origins, 4)])
        for key, index, width in (("d7", days, 7), ("t8", seq, 8), ("d14", days, 14)):
            ci = lib.intervals(index, width, gap)
            item[key] = None if ci is None else ci.tolist()
        if name == "selected":
            item["adjusted"] = adjusted(days, gap)
        result[name] = item
    return result


def decide(scores):
    result = {}
    for name in PRIMARY:
        cells = [scores[f][name] for f in lib.FARMS]
        positive = [f for f, item in zip(lib.FARMS, cells) if min(item["d7"][0], item["t8"][0]) > 0]
        avg = float(np.mean([item["mean"] for item in cells]))
        passed = avg >= .1 and len(positive) >= 2 and min(x["mean"] for x in cells) > 0
        result[name] = dict(mean=avg, positive=positive, passed=passed)
    return result


def run(logs, smoke, work):
    import lightgbm as lgb
    roots = archives(logs)
    protocol = json.loads(prior.source.PROTOCOL.read_bytes())
    git = prior.source.git_identity()
    lib.check(git[0] and not git[1], "clean Git identity required")
    records, selected, scores = {}, {}, {}
    for split in ("V1", "V2"):
        with ProcessPoolExecutor(max_workers=3) as pool:
            tasks = {f: pool.submit(run_farm, logs, roots, work, f, split, smoke) for f in lib.FARMS}
            records[split] = {f: job.result() for f, job in tasks.items()}
        for farm, (_, rated) in lib.FARMS.items():
            ref = reference(logs, farm, split, smoke)
            with np.load(work / f"{farm}_{split}.npz") as z:
                pred = {k: z[k] for k in z.files if k not in ("issue", "turbines", "confidence")}
            if split == "V1":
                edge = protocol["farms"][farm]["utc_edges"][2]
                selected[farm] = choose(ref, pred, np.datetime64(edge, "ns").astype(np.int64))
            else:
                lib.check(ref["issue"].min() >= selected[farm]["cutoff"], "V2 boundary")
                pred.update(extra(pred, selected[farm], rated))
                scores[farm] = score(ref, pred)
        if split == "V1":
            write(work / "selection.json", selected)
            print("V1 locked", selected, flush=True)
    result = dict(git=git, inputs=PIN, plan=lib.digest(HERE / "PLAN.md"), smoke=smoke,
                  numpy=np.__version__, lightgbm=lgb.__version__, runs=records, scores=scores,
                  decisions={} if smoke else decide(scores))
    write(work / "results.json", result)
    write(work / "sha256.json", {p.name: lib.digest(p) for p in sorted(work.iterdir())})
    print("decisions", result["decisions"], flush=True)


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
        run(logs, args.mode == "smoke", Path(tmp))
        Path(tmp).rename(dest)
