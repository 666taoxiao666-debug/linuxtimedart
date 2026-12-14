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
from scripts import paired_gain_v7 as method

THIRD = {"smoke": "4a2e84131f3e6e8257de18294c31fb7d5806b35a3c3a7a38b7ffc1b9aec0163b",
        "dev": "6e71bce0c9fbdc0afc861d3052dd0e1b91f096bd82182a908b02f4b09af96dce"}


FOURTH = {"smoke": "21d7941b43fc13658416488ebcea8da1839836a69d54d1f7a37fd74b8949aa1b",
        "dev": "e01d45382102ed842c7dbbec34e52201e2cd6f157e03913beb869a6b87c1f32d"}


FIFTH = {"smoke": "7f2838fdbd6dedc4b5122be5eddb255cda6ba0960e1c4c28c2ef94bc5c42de42",
        "dev": "0b52bc1b932de2f33c8b5661664f5299a022dfdaaf08c67ae49ba780fc393b16"}


PINS = {"smoke": "776e7b25505c4701f25ae655e684589795b5872d0d574fff750a48c4f0c69805",
        "dev": "f8618642f83416d679db32ab6bfcd7372290276f5fbfeba05cd82dbf491885a0"}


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


def read_inputs(sample, split, power_folder, wind_folder, farm, curve, temperatures):
    data.check_keys(sample["issue"], sample["times"])
    batch = dict(issue=sample["issue"], turbines=sample["turbines"])
    preds = {}
    with np.load(power_folder / f"{split}.npz") as old, np.load(wind_folder / f"{split}.npz") as wind:
        for key in ("issue", "turbines"):
            np.testing.assert_array_equal(old[key], sample[key])
            np.testing.assert_array_equal(wind[key], sample[key])
        for key in ("LUG", "direct"):
            batch[key] = old[key].astype(float)
        if split != "B3":
            preds = {k: old[k].astype(float) for k in method.BASE if k not in ("balanced", "response")}
            preds["balanced"] = wind["balanced"]
        batch["probs"] = method.v6.probabilities(wind, temperatures)
    batch["last"] = farm["rows"][sample["idx"][:, -1]].astype(float)
    batch["prev"] = farm["rows"][sample["idx"][:, -2]].astype(float)
    batch.update(method.v6.conditions(batch["last"], curve, farm["rated"]))
    return batch, preds


def run_farm(name, logs, mode, third, fourth, previous, meta, sixth, prior, work):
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
    start = int(sample["issue"].min())
    end = int(sample["issue"].max()) + 5 * data.HOUR
    if not meta["gain_last_label"] <= start == meta["first_B3"]:
        raise ValueError("B3 start mismatch")
    if not end == meta["B3_last_label"] <= first == meta["first_V1"]:
        raise ValueError("B3 cutoff mismatch")
    prefix = train["issue"] + 5 * data.HOUR <= start
    curve = method.v6.reference(farm["rows"][train["idx"][prefix, -1]].astype(float))
    result = dict(train_windows=int(prefix.sum()), B3_windows=len(sample["issue"]),
                  gain_last_label=int(train["issue"][prefix].max()) + 5 * data.HOUR,
                  first_B3=start, B3_last_label=end, first_V1=first, curve=curve)
    if curve != prior["curve"] or prior["B3_windows"] != len(sample["issue"]):
        raise ValueError("Reference curve or B3 mismatch")
    params = json.loads((sixth / "fit.json").read_bytes())
    projections = {k: params[k]["projection"] for k in ("response", "local", "no_state")}
    temp = meta["temperatures"]
    folder = work / name
    folder.mkdir()
    batch, _ = read_inputs(sample, "B3", third, previous, farm, curve, temp)
    print(name, "estimate action payoffs", len(batch["issue"]), flush=True)
    fitted = method.train(batch, projections, farm["rated"], sample["truth"])
    np.savez(folder / "policy.npz", **fitted)
    for split in source.SPLITS:
        sample = farm["splits"][split]
        batch, preds = read_inputs(sample, split, fourth, previous, farm, curve, temp)
        with np.load(sixth / f"{split}.npz") as z:
            for key in ("issue", "turbines"):
                np.testing.assert_array_equal(z[key], sample[key])
            preds["response"] = z["response"]
        new, cells = method.predict(batch, projections, farm["rated"], fitted)
        preds.update(new)
        result[split] = method.score(batch, sample["truth"], preds)
        np.savez(folder / f"{split}.npz", issue=batch["issue"], turbines=batch["turbines"],
                 cells=cells, **new)
    print(name, "complete", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=list(PINS), required=True)
    args = parser.parse_args()
    logs = args.logs.resolve(strict=True)
    dest = logs / "paired_gain_v7" / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    third, _ = archive(logs, args.mode, 3, THIRD, "1946f0bf09ff8b6cc7fee7277f96711c3ed925fb")
    fourth, _ = archive(logs, args.mode, 4, FOURTH, "25c102cb1f7208abea375bb9fd70acc4c48cdaa3")
    previous, meta = archive(logs, args.mode, 5, FIFTH, "6814be1c59567aa00cddcd14a3e9bd235cfc0d15")
    sixth, prior = archive(logs, args.mode, 6, PINS, "79b3efb2aa10fdb7bf2a4942c44bb30eef51691b")
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".run-") as tmp:
        work = Path(tmp)
        with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {f: pool.submit(run_farm, f, logs, args.mode, third / f, fourth / f, previous / f, meta[f],
                                   sixth / f, prior[f], work)
                    for f in source.FARMS}
            results = {f: job.result() for f, job in jobs.items()}
        decisions = method.decisions(results, args.mode == "smoke")
        report = dict(git=source.git_identity(), mode=args.mode, numpy=np.__version__,
                      third_sha256=THIRD[args.mode], fourth_sha256=FOURTH[args.mode],
                      fifth_sha256=FIFTH[args.mode], source_sha256=PINS[args.mode],
                      protocol=source.PROTOCOL_SHA256, seed=method.v2.SEED,
                      farms=results, decisions=decisions)
        (work / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        hashes = {p.relative_to(work).as_posix(): data.file_sha(p) for p in work.rglob("*") if p.is_file()}
        (work / "sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        work.rename(dest)
    print("Completed", dest, decisions, flush=True)


if __name__ == "__main__":
    main()
