"""Fit and evaluate wind probabilities and balanced corrections on archived development predictions."""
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
from scripts import paired_gain_v5 as method

THIRD = {"smoke": "4a2e84131f3e6e8257de18294c31fb7d5806b35a3c3a7a38b7ffc1b9aec0163b",
        "dev": "6e71bce0c9fbdc0afc861d3052dd0e1b91f096bd82182a908b02f4b09af96dce"}


PINS = {"smoke": "21d7941b43fc13658416488ebcea8da1839836a69d54d1f7a37fd74b8949aa1b",
        "dev": "e01d45382102ed842c7dbbec34e52201e2cd6f157e03913beb869a6b87c1f32d"}


def archive(logs, mode, version, pins, commit):
    root = logs / f"paired_gain_v{version}" / mode
    manifest = json.loads(data.verified(root / "sha256.json", pins[mode]).read_bytes())
    for name, sha in manifest.items():
        data.verified(root / name, sha)
    report = json.loads((root / "results.json").read_bytes())
    if report["mode"] != mode or report["git"] != [commit, False]:
        raise ValueError("Prediction archive mismatch")
    if report["protocol"] != source.PROTOCOL_SHA256:
        raise ValueError("Input protocol mismatch")
    return root, report["farms"]


def read_batch(folder, split, sample):
    with np.load(folder / f"{split}.npz") as z:
        for key in ("issue", "turbines"):
            np.testing.assert_array_equal(z[key], sample[key])
        keys = ("direct",) if split == "B3" else method.BASE
        return {k: z[k].astype(float) for k in keys}


def save_batch(folder, split, sample, raw, **extra):
    np.savez(folder / f"{split}.npz", issue=sample["issue"], turbines=sample["turbines"], **raw, **extra)


def run_farm(name, logs, mode, third, previous, meta, work):
    print(name, "prepare", flush=True)
    protocol = data.lock_protocol(source.PROTOCOL, source.PROTOCOL_SHA256, source.PROTOCOL_SHA256)
    i0 = source.local_json("configs/i0_protocol.json", protocol["pins"]["protocol_files"]["configs/i0_protocol.json"])
    settings = source.settings(protocol, mode)
    settings["delays"] = method.v2.DELAYS
    farm = source.prepare_farm(logs, name, protocol, settings, i0)
    first = int(farm["splits"]["V1"]["issue"].min())
    train = farm["splits"]["train"]
    mature = train["issue"] + 5 * data.HOUR <= first
    sample = source.subset(train, farm["folds"][2]["holdout"] & mature)
    direct = read_batch(third, "B3", sample)["direct"]
    start = int(sample["issue"].min())
    end = int(sample["issue"].max()) + 5 * data.HOUR
    if not meta["gain_last_label"] <= start == meta["first_B3"]:
        raise ValueError("B3 start mismatch")
    if not end == meta["B3_last_label"] <= first == meta["first_V1"]:
        raise ValueError("B3 cutoff mismatch")
    issue = train["issue"]
    history = np.unique(issue[issue < start])
    cutoff = history[int(.85 * len(history))]
    fit = source.subset(train, issue + 5 * data.HOUR <= cutoff)
    cal = source.subset(train, (issue >= cutoff) & (issue + 5 * data.HOUR <= start))
    folder = work / name
    folder.mkdir()
    print(name, "fit wind", len(fit["issue"]), "calibrate", len(cal["issue"]), flush=True)
    rows, rated = farm["rows"], farm["rated"]
    labels = method.wind_labels(fit, rows)
    models = method.train(farm, fit, labels, mode == "smoke")
    for arm, model in models.items():
        model.save_model(str(folder / f"{arm}.txt"))
    cal_labels = method.wind_labels(cal, rows)
    raw = method.probabilities(models, farm, cal)
    temp = method.temperatures(raw, cal_labels)
    save_batch(folder, "cal", cal, raw, labels=cal_labels)
    result = dict(train_windows=len(fit["issue"]), train_matched=int((labels < 3).sum()),
                  cal_windows=len(cal["issue"]), cal_matched=int((cal_labels < 3).sum()),
                  B3_windows=len(direct), first_B3=start, B3_last_label=end, first_V1=first,
                  fit_last_label=int(fit["issue"].max()) + 5 * data.HOUR, first_cal=int(cutoff),
                  gain_last_label=int(cal["issue"].max()) + 5 * data.HOUR, temperatures=temp)
    print(name, "fit power", len(direct), flush=True)
    raw = method.probabilities(models, farm, sample)
    anchor = rows[sample["idx"][:, -1], data.POWER]
    fitted = method.correction(raw, temp, direct, anchor, rated, training=sample)
    result["parameters"] = fitted
    save_batch(folder, "B3", sample, raw)
    for split in source.SPLITS:
        sample = farm["splits"][split]
        predictions = read_batch(previous, split, sample)
        raw = method.probabilities(models, farm, sample)
        anchor = rows[sample["idx"][:, -1], data.POWER]
        preds, probs = method.correction(raw, temp, predictions["direct"], anchor, rated, fitted=fitted)
        predictions.update(preds)
        measured = method.wind_labels(sample, rows)
        result[split] = method.score(sample, predictions, probs, raw, measured)
        save_batch(folder, split, sample, raw, labels=measured, **preds)
    print(name, "complete", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=list(PINS), required=True)
    args = parser.parse_args()
    logs = args.logs.resolve(strict=True)
    dest = logs / "paired_gain_v5" / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    third, meta = archive(logs, args.mode, 3, THIRD, "1946f0bf09ff8b6cc7fee7277f96711c3ed925fb")
    previous, _ = archive(logs, args.mode, 4, PINS, "25c102cb1f7208abea375bb9fd70acc4c48cdaa3")
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".run-") as tmp:
        work = Path(tmp)
        with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {f: pool.submit(run_farm, f, logs, args.mode, third / f, previous / f, meta[f], work)
                    for f in source.FARMS}
            results = {f: job.result() for f, job in jobs.items()}
        decisions = method.decisions(results, args.mode == "smoke")
        report = dict(git=source.git_identity(), mode=args.mode, numpy=np.__version__,
                      third_sha256=THIRD[args.mode], source_sha256=PINS[args.mode], protocol=source.PROTOCOL_SHA256, seed=method.v2.SEED,
                      farms=results, decisions=decisions)
        (work / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        hashes = {p.relative_to(work).as_posix(): data.file_sha(p) for p in work.rglob("*") if p.is_file()}
        (work / "sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        work.rename(dest)
    print("Completed", dest, decisions, flush=True)


if __name__ == "__main__":
    main()
