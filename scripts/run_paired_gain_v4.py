"""Fit and evaluate signed conditional corrections on archived development predictions."""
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
from scripts import paired_gain_v4 as method

PINS = {"smoke": "4a2e84131f3e6e8257de18294c31fb7d5806b35a3c3a7a38b7ffc1b9aec0163b",
        "dev": "6e71bce0c9fbdc0afc861d3052dd0e1b91f096bd82182a908b02f4b09af96dce"}


def archive(logs, mode):
    root = logs / "paired_gain_v3" / mode
    manifest = json.loads(data.verified(root / "sha256.json", PINS[mode]).read_bytes())
    for name, sha in manifest.items():
        data.verified(root / name, sha)
    report = json.loads((root / "results.json").read_bytes())
    if report["mode"] != mode or report["git"] != ["1946f0bf09ff8b6cc7fee7277f96711c3ed925fb", False]:
        raise ValueError("Third version archive mismatch")
    if report["protocol"] != source.PROTOCOL_SHA256:
        raise ValueError("Input protocol mismatch")
    return root, report["farms"]


def read_batch(folder, split, sample):
    with np.load(folder / f"{split}.npz") as z:
        for key in ("issue", "turbines"):
            np.testing.assert_array_equal(z[key], sample[key])
        keys = ("issue", "turbines", "LUG", "direct", "hour", "wind", "gfs", "motion", "load")
        if split != "B3":
            keys += ("solo", "joint", "tree")
        return {k: z[k] for k in keys}


def run_farm(name, logs, mode, previous, meta, work):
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
    b3 = read_batch(previous, "B3", sample)
    start = int(b3["issue"].min())
    end = int(b3["issue"].max()) + 5 * data.HOUR
    if not meta["gain_last_label"] <= start == meta["first_B3"]:
        raise ValueError("B1+B2 cutoff mismatch")
    if not end == meta["B3_last_label"] <= first == meta["first_V1"]:
        raise ValueError("B3 cutoff mismatch")
    result = {k: meta[k] for k in ("gain_last_label", "first_B3", "B3_last_label", "first_V1",
                                  "train_windows", "B3_windows")}
    result["origins"] = len(np.unique(b3["issue"]))
    folder = work / name
    folder.mkdir()
    print(name, "fit direction and cost", flush=True)
    weights = method.fit(b3, sample["truth"], farm["rated"])
    np.savez(folder / "weights.npz", **weights)
    for split in source.SPLITS:
        sample = farm["splits"][split]
        batch = read_batch(previous, split, sample)
        preds = method.predict(batch, weights, farm["rated"])
        result[split] = method.score(batch, sample["truth"], preds)
        np.savez(folder / f"{split}.npz", issue=batch["issue"], turbines=batch["turbines"], **preds)
    print(name, "complete", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=list(PINS), required=True)
    args = parser.parse_args()
    logs = args.logs.resolve(strict=True)
    dest = logs / "paired_gain_v4" / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    previous, meta = archive(logs, args.mode)
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".run-") as tmp:
        work = Path(tmp)
        with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {f: pool.submit(run_farm, f, logs, args.mode, previous / f, meta[f], work)
                    for f in source.FARMS}
            results = {f: job.result() for f, job in jobs.items()}
        decisions = method.decisions(results, args.mode == "smoke")
        report = dict(git=source.git_identity(), mode=args.mode, numpy=np.__version__,
                      source_sha256=PINS[args.mode], protocol=source.PROTOCOL_SHA256, seed=method.v2.SEED,
                      farms=results, decisions=decisions)
        (work / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        hashes = {p.relative_to(work).as_posix(): data.file_sha(p) for p in work.rglob("*") if p.is_file()}
        (work / "sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        work.rename(dest)
    print("Completed", dest, decisions, flush=True)


if __name__ == "__main__":
    main()
