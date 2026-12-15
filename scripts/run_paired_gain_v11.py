"""Replay the weather-conditioned joint decision on pinned development predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_paired_gain_v9 as prior
from scripts import paired_gain_v11 as model

PINS = {"smoke": "85c6f0de1d56129f20e70f619653d56b5647c3b810a3fa927a843f0225eb973a",
        "dev": "114f24449307e26537927af7e72d1f4c2d8285e16176342b3ea239024f034295"}


def run(logs, mode, work):
    roots, hashes, info = prior.inputs(logs, mode)
    roots[9] = logs / "paired_gain_v9" / mode
    roots[10] = logs / "paired_gain_v10" / mode
    hashes[10] = prior.keys.archive(roots[10], PINS[mode])
    meta = json.loads((roots[10] / "results.json").read_bytes())
    if (meta["git"] != ["50a3de152eb5f1e91d968a464aee78682831b4f1", False]
            or meta["mode"] != mode or meta["protocol"] != prior.source.PROTOCOL_SHA256):
        raise ValueError("Unexpected V10 run")
    hashes[9] = prior.keys.archive(roots[9], meta["inputs"]["9"]["sha256"])
    for version in range(4, 10):
        prior.keys.check(hashes[version] == meta["inputs"][str(version)], "input chain")
    summary = {}
    for farm, (_, rated) in prior.keys.FARMS.items():
        folder = work / farm
        folder.mkdir()
        with np.load(roots[7] / farm / "policy.npz") as old, np.load(roots[8] / farm / "policy.npz") as new:
            policy = prior.model.prior(old["table_response"], new["value"], old["forced"], rated)
        temperature = info[farm]["temperatures"]["LUG"]
        summary[farm] = {}
        for split in ("V1", "V2"):
            ref = prior.keys.references(ROOT, logs / "X2/x2_91d4d20/a/A/keys", farm, split, mode == "smoke")
            issue = ref["issue"]
            np.testing.assert_array_equal(prior.data.availability(ref["times"])[:, -1], issue + 5 * prior.data.HOUR)
            power, cells, wind = prior.read(roots, farm, split, ref, temperature)
            with np.load(roots[5] / farm / f"{split}.npz") as z:
                p = z["LUG"].astype(float) ** (1. / np.array(temperature)[:, None])
                p /= p.sum(axis=-1, keepdims=True)
                label = z["labels"]
                np.testing.assert_allclose(p[..., 2] - p[..., 0], wind, atol=1e-12)
                prior.keys.check(label.shape == ref["truth"].shape and np.isin(label, range(4)).all(), "wind")
            with np.load(roots[9] / farm / f"{split}.npz") as nine, np.load(
                    roots[10] / farm / f"{split}.npz") as ten:
                for key in ("issue", "turbines"):
                    np.testing.assert_array_equal(nine[key], ref[key])
                    np.testing.assert_array_equal(ten[key], ref[key])
                power.update(ninth=nine["dynamic"], free=nine["no_penalty"], tenth=ten["dynamic"])
                np.testing.assert_array_equal(power["free"], ten["free"])
                np.testing.assert_array_equal(power["ninth"], ten["ninth"])
                values, diagnostics = model.replay(ref, power["direct"], cells, p, label, policy,
                                                    nine["drift"], ten["penalty"], rated)
            summary[farm][split] = prior.model.score(issue, ref["truth"], {**power, **values})
            np.savez(folder / f"{split}.npz", issue=issue, turbines=ref["turbines"],
                     **diagnostics, **values)
            print(farm, split, len(issue), summary[farm][split]["mae"]["dynamic"], flush=True)
    return dict(git=prior.source.git_identity(), numpy=np.__version__, mode=mode, inputs=hashes,
                protocol=prior.source.PROTOCOL_SHA256, seed=prior.model.v2.SEED,
                farms=summary, decisions=model.decisions(summary, mode == "smoke"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=list(PINS), required=True)
    args = parser.parse_args()
    logs = args.logs.resolve(strict=True)
    dest = logs / "paired_gain_v11" / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".run-") as tmp:
        work = Path(tmp)
        result = run(logs, args.mode, work)
        (work / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        manifest = {p.relative_to(work).as_posix(): prior.data.file_sha(p) for p in work.rglob("*") if p.is_file()}
        (work / "sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        work.rename(dest)
    print(dest, result["decisions"])


if __name__ == "__main__":
    main()
