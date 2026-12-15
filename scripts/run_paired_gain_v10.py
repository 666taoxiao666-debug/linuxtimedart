"""Replay the learned risk charge on pinned development predictions."""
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
from scripts import paired_gain_v10 as model

PINS = {"smoke": "e93cf4f31d113024a0d51af156e074a2d0f2cfea15f27aee667631db617d7c24",
        "dev": "8c991e5c60b6fbc1f0cbaea0683c82572f219ed9d2f69d5a3dfe5ae87983823c"}


def run(logs, mode, work):
    roots, hashes, info = prior.inputs(logs, mode)
    roots[9] = logs / "paired_gain_v9" / mode
    hashes[9] = prior.keys.archive(roots[9], PINS[mode])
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
                stable = p[..., 1] / p.sum(axis=-1)
            with np.load(roots[9] / farm / f"{split}.npz") as z:
                for key in ("issue", "turbines"):
                    np.testing.assert_array_equal(z[key], ref[key])
                values, penalty, support = model.replay(issue, ref["truth"], power["direct"], cells,
                                                       wind, stable, policy, z["drift"], rated)
                np.testing.assert_array_equal(values["free"], z["no_penalty"])
                np.testing.assert_array_equal(values["ninth"], z["dynamic"])
            summary[farm][split] = prior.model.score(issue, ref["truth"], {**power, **values})
            np.savez(folder / f"{split}.npz", issue=issue, turbines=ref["turbines"],
                     penalty=penalty, support=support, **values)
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
    dest = logs / "paired_gain_v10" / args.mode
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
