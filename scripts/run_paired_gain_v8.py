"""Fit and evaluate selective power actions on archived development predictions."""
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
from scripts import paired_gain_v8 as method
from scripts import run_paired_gain_v7 as prior

PINS = {"smoke": "3ecac592da490af01152a07ac6c45073dcc2fbe19bcec287fede6d9181dd993b",
        "dev": "07131a8f99b36c185fcfc3f7e8f3fbadb7e65b2c99f496a044b35edfd3eaf59b"}


def run_farm(name, logs, mode, third, fourth, previous, meta, sixth, seventh, work):
    print(name, "prepare", flush=True)
    protocol = data.lock_protocol(source.PROTOCOL, source.PROTOCOL_SHA256, source.PROTOCOL_SHA256)
    i0 = source.local_json("configs/i0_protocol.json", protocol["pins"]["protocol_files"]["configs/i0_protocol.json"])
    settings = source.settings(protocol, mode)
    settings["delays"] = method.v7.v2.DELAYS
    farm = source.prepare_farm(logs, name, protocol, settings, i0)
    first = int(farm["splits"]["V1"]["issue"].min())
    train = farm["splits"]["train"]
    mature = train["issue"] + 5 * data.HOUR <= first
    sample = source.subset(train, farm["folds"][2]["holdout"] & mature)
    start = int(sample["issue"].min())
    end = int(sample["issue"].max()) + 5 * data.HOUR
    if not meta["gain_last_label"] <= start == meta["first_B3"]:
        raise ValueError("B3 start mismatch")
    if not end == meta["B3_last_label"] <= first == meta["first_V1"]:
        raise ValueError("B3 cutoff mismatch")
    prefix = train["issue"] + 5 * data.HOUR <= start
    curve = method.v7.v6.reference(farm["rows"][train["idx"][prefix, -1]].astype(float))
    result = dict(train_windows=int(prefix.sum()), B3_windows=len(sample["issue"]),
                  gain_last_label=int(train["issue"][prefix].max()) + 5 * data.HOUR,
                  first_B3=start, B3_last_label=end, first_V1=first, curve=curve)
    if result != {k: seventh[name][k] for k in result}:
        raise ValueError("Mismatch against archived V7 training periods")
    folder = work / name
    folder.mkdir()
    temp = meta["temperatures"]
    batch, _ = prior.read_inputs(sample, "B3", third, previous, farm, curve, temp)
    print(name, "forward calibration", len(batch["issue"]), flush=True)
    fitted = method.train(batch, sample["truth"], farm["rated"])
    archive = logs / "paired_gain_v7" / mode / name
    with np.load(archive / "policy.npz") as old:
        method.actions(old, fitted, farm["rated"])
    np.savez(folder / "policy.npz", **fitted)
    for split in source.SPLITS:
        sample = farm["splits"][split]
        batch, preds = prior.read_inputs(sample, split, fourth, previous, farm, curve, temp)
        with np.load(sixth / f"{split}.npz") as six, np.load(archive / f"{split}.npz") as seven:
            for key in ("issue", "turbines"):
                np.testing.assert_array_equal(six[key], sample[key])
                np.testing.assert_array_equal(seven[key], sample[key])
            preds.update(response=six["response"], selective=seven["selective"])
            cells = seven["cells"]
        new = {k: batch["direct"] + fitted[k][cells] for k in ("calibrated", *method.CONTROLS)}
        preds.update(new)
        result[split] = method.score(batch["issue"], sample["truth"], preds)
        np.savez(folder / f"{split}.npz", issue=batch["issue"], turbines=batch["turbines"], **new)
    print(name, "complete", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=list(PINS), required=True)
    args = parser.parse_args()
    logs = args.logs.resolve(strict=True)
    dest = logs / "paired_gain_v8" / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    third, _ = prior.archive(logs, args.mode, 3, prior.THIRD, "1946f0bf09ff8b6cc7fee7277f96711c3ed925fb")
    fourth, _ = prior.archive(logs, args.mode, 4, prior.FOURTH, "25c102cb1f7208abea375bb9fd70acc4c48cdaa3")
    previous, meta = prior.archive(logs, args.mode, 5, prior.FIFTH, "6814be1c59567aa00cddcd14a3e9bd235cfc0d15")
    sixth, _ = prior.archive(logs, args.mode, 6, prior.PINS, "79b3efb2aa10fdb7bf2a4942c44bb30eef51691b")
    _, seventh = prior.archive(logs, args.mode, 7, PINS, "6ebd494dd4cccf9d700ed22ef5f6d549b539ac9d")
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".run-") as tmp:
        work = Path(tmp)
        with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {f: pool.submit(run_farm, f, logs, args.mode, third / f, fourth / f, previous / f, meta[f],
                                   sixth / f, seventh, work)
                    for f in source.FARMS}
            results = {f: job.result() for f, job in jobs.items()}
        decisions = method.decisions(results, args.mode == "smoke")
        report = dict(git=source.git_identity(), mode=args.mode, numpy=np.__version__,
                      third_sha256=prior.THIRD[args.mode], fourth_sha256=prior.FOURTH[args.mode],
                      sixth_sha256=prior.PINS[args.mode], fifth_sha256=prior.FIFTH[args.mode], source_sha256=PINS[args.mode],
                      protocol=source.PROTOCOL_SHA256, seed=method.v7.v2.SEED,
                      farms=results, decisions=decisions)
        (work / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        hashes = {p.relative_to(work).as_posix(): data.file_sha(p) for p in work.rglob("*") if p.is_file()}
        (work / "sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        work.rename(dest)
    print("Completed", dest, decisions, flush=True)


if __name__ == "__main__":
    main()
