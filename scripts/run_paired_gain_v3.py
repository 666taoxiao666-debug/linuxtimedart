"""Development-only replay, feature ablations and conditional residual calibration."""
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
from scripts import paired_gain_v2 as v2
from scripts import run_paired_gain_v2 as old
from scripts import paired_gain_v3 as method

PINS = {"smoke": "77efb72ae71bada1afe5fe8951771fd9551c1e67b4f90299d5d7b9180acacddd",
        "dev": "a51de95b685af70e77e40006be60c9f1375557a42979b7f578b0a97319ba4a20"}


def archive(logs, mode):
    root = logs / "paired_gain_v2" / mode
    manifest = json.loads(data.verified(root / "sha256.json", PINS[mode]).read_bytes())
    for name, sha in manifest.items():
        data.verified(root / name, sha)
    report = json.loads((root / "results.json").read_bytes())
    if report["mode"] != mode or report["git"] != ["f7b05719ff30cef795e0b6c10a37fe048654dc9b", False]:
        raise ValueError("Wrong second-version model source")
    if report["source_sha256"] != old.PINS[mode]:
        raise ValueError("First-version source mismatch")
    return root, report["farms"]


def ablate(farm, previous, saved, cutoff, batches, outputs, folder, smoke):
    chunks, labels = [], []
    for fold in (1, 2):
        print(farm["farm"], "replay", fold, flush=True)
        s, predictions = old.replay(farm, fold, previous, saved)
        batch, keep = old.mature(v2.build(farm, s, predictions), cutoff)
        chunks.append(batch)
        labels.append(s["truth"][keep])
    train = old.combine(chunks)
    truth = np.concatenate(labels)
    del chunks, labels
    if len(truth) != saved["gain_rows"] or train["issue"].max() + 5 * data.HOUR > cutoff:
        raise ValueError("Training cohort mismatch")
    x = v2.design(train, "direct")
    if x.shape[1] != len(method.COLUMNS):
        raise ValueError("V2 design mismatch")
    residual = truth[:, None, :] - train["LUG"].astype(float)
    matrices = {s: v2.design(batches[s], "direct") for s in source.SPLITS}
    for name, cols in method.ABLATIONS.items():
        print(farm["farm"], "fit", name, flush=True)
        model = v2.train(x[:, cols], residual, folder / f"{name}.txt", smoke)
        for split, matrix in matrices.items():
            base = batches[split]["LUG"]
            delta = model.predict(matrix[:, cols], num_threads=4)
            outputs[split][name] = base + delta.reshape(base.shape)
    return int(train["issue"].max()) + 5 * data.HOUR


def run_farm(name, logs, mode, previous, saved, second, meta, work):
    import lightgbm as lgb
    print(name, "preparing", flush=True)
    protocol = data.lock_protocol(source.PROTOCOL, source.PROTOCOL_SHA256, source.PROTOCOL_SHA256)
    i0 = source.local_json("configs/i0_protocol.json", protocol["pins"]["protocol_files"]["configs/i0_protocol.json"])
    smoke = mode == "smoke"
    settings = source.settings(protocol, mode)
    settings["delays"] = v2.DELAYS
    farm = source.prepare_farm(logs, name, protocol, settings, i0)
    if saved["inputs"] != farm["inputs"] or saved["binding"] != farm["binding"]:
        raise ValueError("Development source mismatch")
    v2.truncate(farm)
    folder = work / name
    folder.mkdir()
    hold = farm["folds"][2]["holdout"]
    sample = source.subset(farm["splits"]["train"], hold)
    start = int(sample["issue"].min())
    first = int(farm["splits"]["V1"]["issue"].min())
    if not meta["gain_last_label"] <= start == meta["first_B3"] or first != meta["first_V1"]:
        raise ValueError("Unexpected B3 boundaries")
    direct = lgb.Booster(model_file=str(second / "direct.txt"))
    batches, truths, outputs = {}, {}, {}
    for split in ("B3", *source.SPLITS):
        s = sample if split == "B3" else farm["splits"][split]
        batch = v2.build(farm, s, old.prior(previous, split, s))
        np.testing.assert_array_equal(batch.pop("bit"), batch["bits"])
        y = s["truth"]
        if split == "B3":
            batch, keep = old.mature(batch, first)
            y = y[keep]
        batch["direct"] = v2.correct(direct, batch, "direct")
        batches[split], truths[split] = batch, y
        if split in source.SPLITS:
            with np.load(second / f"{split}.npz") as z:
                for k in ("issue", "turbines", "LG", "LUG", "direct"):
                    np.testing.assert_array_equal(batch[k], z[k])
                outputs[split] = {k: z[k] for k in ("LUG", "direct", "solo")}
    b3 = batches["B3"]
    last = int(b3["issue"].max()) + 5 * data.HOUR
    if last != meta["B3_last_label"] or last > first or len(b3["issue"]) != meta["B3_windows"]:
        raise ValueError("Calibration cohort mismatch")
    result = {k: meta[k] for k in ("gain_last_label", "first_B3", "B3_last_label", "first_V1",
                                  "train_windows", "B3_windows")}
    print(name, "fit conditional curves", flush=True)
    ctx = method.contexts(b3, farm["rated"])
    weights = method.fit(b3, ctx, truths["B3"])
    np.savez(folder / "weights.npz", **weights)
    np.savez(folder / "B3.npz", issue=b3["issue"], turbines=b3["turbines"],
             LUG=b3["LUG"], direct=b3["direct"], **ctx)
    tree = v2.fit_residual(b3, truths["B3"], "unit", folder, smoke)
    end = ablate(farm, previous, saved, start, batches, outputs, folder, smoke)
    if end != meta["gain_last_label"]:
        raise ValueError("Maturity differs from V2")
    for split, preds in outputs.items():
        b = batches[split]
        ctx = method.contexts(b, farm["rated"])
        preds.update(method.predict(b, ctx, weights))
        preds["tree"] = v2.correct(tree, b, "unit")
        with np.load(second / f"{split}.npz") as z:
            if "unit" in z:
                np.testing.assert_array_equal(z["unit"], preds["tree"])
        result[split] = method.score(b["issue"], ctx, truths[split], preds, weights)
        np.savez(folder / f"{split}.npz", issue=b["issue"], turbines=b["turbines"], **ctx, **preds)
    print(name, "complete", flush=True)
    return result


def main():
    import lightgbm
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=list(PINS), required=True)
    args = parser.parse_args()
    logs = args.logs.resolve(strict=True)
    dest = logs / "paired_gain_v3" / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    previous, saved = old.archive(logs, args.mode)
    second, meta = archive(logs, args.mode)
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".run-") as tmp:
        work = Path(tmp)
        with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {f: pool.submit(run_farm, f, logs, args.mode, previous / f, saved[f], second / f, meta[f], work)
                    for f in source.FARMS}
            results = {f: job.result() for f, job in jobs.items()}
        decisions = method.decisions(results, args.mode == "smoke")
        report = dict(git=source.git_identity(), mode=args.mode, numpy=np.__version__, lightgbm=lightgbm.__version__,
                      source_sha256=PINS[args.mode], protocol=source.PROTOCOL_SHA256, seed=v2.SEED,
                      farms=results, decisions=decisions)
        (work / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        hashes = {p.relative_to(work).as_posix(): data.file_sha(p) for p in work.rglob("*") if p.is_file()}
        (work / "sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        work.rename(dest)
    print("Completed", dest, decisions, flush=True)


if __name__ == "__main__":
    main()
