"""Development-only replay and residual learning for the second paired gain experiment."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import latency_voi_step1_lib as data
from scripts import run_latency_voi_step1 as source
from scripts import paired_gain_v2 as method

PINS = {"smoke": "986e10d3e5b5acf161d7617fe9fe21bcba2cb3fef061438add61321683212cbe",
        "dev": "86cca75e02262c71ed084b906bf486bbae1f463b07de1ac7159a4b83760f6fc9"}


def archive(logs, mode):
    root = logs / "paired_gain_v1" / mode
    manifest = json.loads(data.verified(root / "sha256.json", PINS[mode]).read_bytes())
    for name, sha in manifest.items():
        data.verified(root / name, sha)
    report = json.loads((root / "results.json").read_bytes())
    if report["mode"] != mode or report["git"] != ["296c87c5cd830822be51dca9499c01fc6c15b6d5", False]:
        raise ValueError("Wrong first-version model source")
    return root, report["farms"]


def replay(farm, fold, folder, saved):
    import lightgbm as lgb
    hold = farm["folds"][fold - 1]["holdout"]
    sample = source.subset(farm["splits"]["train"], hold)
    predictions = {}
    for info in ("LG", "LUG"):
        label = f"{info}_{fold}"
        meta = saved["fits"][label]
        if not meta["tail_last_label"] <= meta["first_forecast"] == int(sample["issue"].min()):
            raise ValueError("Fold date mismatch")
        scaler = meta["scaler"]
        std = data.apply_scaler(farm["rows"], scaler)
        hist, const = data.standardize_tables(farm["tables"], scaler["gfs_mean"], scaler["gfs_scale"])
        models = [lgb.Booster(model_file=str(folder / label / f"h{h}.txt")) for h in range(1, 5)]
        variants = []
        for tag in method.TAGS:
            vid = np.full(len(sample["issue"]), farm["vix"][tag], int)
            features = data.tree_matrix(std, sample["idx"], hist, const, sample["hidx"], vid,
                                        info, sample["turbines"], sample["retrofit"])
            forecasts = np.column_stack([m.predict(features, num_threads=4) for m in models])
            variants.append(forecasts.astype(np.float32))
        del std
        all_values = np.stack(variants, axis=1)
        if not np.isfinite(all_values).all():
            raise ValueError("Nonfinite OOF predictions")
        # Match the original archived float32 normalization and conversion back to kW.
        predictions[info] = all_values / farm["rated"] * farm["rated"]
    return sample, predictions


def prior(folder, split, sample):
    with np.load(folder / f"{split}.npz") as z:
        for key in ("issue", "turbines"):
            np.testing.assert_array_equal(z[key], sample[key])
        return {k: z[k] for k in ("LG", *method.REFERENCES, "bit")}


def mature(batch, cutoff):
    mask = batch["issue"] + 5 * data.HOUR <= cutoff
    if not mask.any():
        raise ValueError("No mature rows")
    return {k: v[mask] for k, v in batch.items()}, mask


def combine(parts):
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def run_farm(name, logs, mode, previous, saved, work):
    print(name, "preparing", flush=True)
    protocol = data.lock_protocol(source.PROTOCOL, source.PROTOCOL_SHA256, source.PROTOCOL_SHA256)
    i0 = source.local_json("configs/i0_protocol.json", protocol["pins"]["protocol_files"]["configs/i0_protocol.json"])
    smoke = mode == "smoke"
    settings = source.settings(protocol, mode)
    settings["delays"] = method.DELAYS
    farm = source.prepare_farm(logs, name, protocol, settings, i0)
    if saved["inputs"] != farm["inputs"] or saved["binding"] != farm["binding"]:
        raise ValueError("Development source mismatch")
    method.truncate(farm)
    folder = work / name
    folder.mkdir()
    sample, forecasts = replay(farm, 3, previous, saved)
    old = prior(previous, "B3", sample)
    max_diff = max(float(np.max(np.abs(forecasts[k][:, :5] - old[k]))) for k in ("LG", "LUG"))
    if max_diff > .0005:
        raise ValueError(f"B3 model replay mismatch {max_diff}")
    start = int(sample["issue"].min())
    first_v1 = int(farm["splits"]["V1"]["issue"].min())
    batches, truths, groups = {}, {}, {}
    for split in ("B3", "V1", "V2"):
        s = sample if split == "B3" else farm["splits"][split]
        batch = method.build(farm, s, prior(previous, split, s))
        np.testing.assert_array_equal(batch.pop("bit"), batch["bits"])
        y = s["truth"]
        if split == "B3":
            batch, keep = mature(batch, first_v1)
            y = y[keep]
        batches[split], truths[split] = batch, y
        groups[split] = method.complete(batch["issue"], batch["turbines"], farm["units"])
    chunks, labels = [], []
    for fold in (1, 2):
        print(name, "replay", fold, flush=True)
        s, pred = replay(farm, fold, previous, saved)
        batch, keep = mature(method.build(farm, s, pred), start)
        chunks.append(batch)
        labels.append(s["truth"][keep])
    train, y = combine(chunks), np.concatenate(labels)
    del chunks, labels
    complete = method.complete(train["issue"], train["turbines"], farm["units"])
    result = dict(replay_error_kw=max_diff, train_windows=len(y), train_complete=len(complete),
                  gain_last_label=int(train["issue"].max()) + 5 * data.HOUR, first_B3=start,
                  B3_complete=len(groups["B3"]), B3_windows=len(truths["B3"]),
                  B3_last_label=int(batches["B3"]["issue"].max()) + 5 * data.HOUR, first_V1=first_v1)
    if len(y) != saved["gain_rows"]:
        raise ValueError("Mismatch in mature gain training windows")
    outputs = {s: {k: batches[s][k] for k in ("LG", *method.REFERENCES)} for s in source.SPLITS}
    for arm in ("direct", "solo", "repeat", "real"):
        print(name, "fit", arm, flush=True)
        model = method.fit_residual(train, y, arm, folder, smoke)
        if arm == "direct":
            batches["B3"]["direct"] = method.correct(model, batches["B3"], arm)
        for split in source.SPLITS:
            b = batches[split]
            power = method.correct(model, b, arm)
            outputs[split][arm] = power
            if arm == "direct":
                b["direct"] = power
                outputs[split]["projected"] = method.project(power, b["LG"], b["LUG"])
    result["group_status"] = "NO_COMPLETE_ROSTER"
    if len(complete) and len(groups["B3"]):
        print(name, "fit farm counts and corrections", flush=True)
        counts = method.fit_counts(train, y, complete, farm["rated"], folder, smoke)
        for b in batches.values():
            b["share"] = method.predict_counts(counts, b)
        for arm in ("unit", "assisted"):
            model = method.fit_residual(batches["B3"], truths["B3"], arm, folder, smoke)
            for split in source.SPLITS:
                outputs[split][arm] = method.correct(model, batches[split], arm)
        if all(len(groups[s]) for s in source.SPLITS):
            result["group_status"] = "SCORED"
    for split, preds in outputs.items():
        b = batches[split]
        result[split] = method.score(b, truths[split], preds, farm["rated"], groups[split])
        np.savez(folder / f"{split}.npz", issue=b["issue"], turbines=b["turbines"],
                 share=b.get("share", np.array([])), **preds)
    print(name, "complete", flush=True)
    return result


def main():
    import lightgbm
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=list(PINS), required=True)
    args = parser.parse_args()
    logs = args.logs.resolve(strict=True)
    dest = logs / "paired_gain_v2" / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    previous, saved = archive(logs, args.mode)
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".run-") as tmp:
        work = Path(tmp)
        with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {f: pool.submit(run_farm, f, logs, args.mode, previous / f, saved[f], work)
                    for f in source.FARMS}
            results = {f: job.result() for f, job in jobs.items()}
        decisions = method.decisions(results, args.mode == "smoke")
        report = dict(git=source.git_identity(), mode=args.mode, numpy=np.__version__, lightgbm=lightgbm.__version__,
                      source_sha256=PINS[args.mode], protocol=source.PROTOCOL_SHA256, seed=method.SEED,
                      farms=results, decisions=decisions)
        (work / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        hashes = {p.relative_to(work).as_posix(): data.file_sha(p) for p in work.rglob("*") if p.is_file()}
        (work / "sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        work.rename(dest)
    print("Completed", dest, decisions, flush=True)


if __name__ == "__main__":
    main()
