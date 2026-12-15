"""Replay paired-gain v9 on verified development windows with delayed feedback."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_paired_gain_v2 as keys
from scripts import latency_voi_step1_lib as data
from scripts import paired_gain_v9 as model
from scripts import run_latency_voi_step1 as source

PINS = {"smoke": "52076eac33b88cd72cbd984a049103324e0d79a287070859ef33358c05d30c18",
        "dev": "a532cb400047a625ce869c9bace36db03b73c7ec7175e805c77426624d948283"}


def inputs(logs, mode):
    data.lock_protocol(source.PROTOCOL, source.PROTOCOL_SHA256, source.PROTOCOL_SHA256)
    roots = {i: logs / f"paired_gain_v{i}" / mode for i in range(4, 9)}
    hashes = {8: keys.archive(roots[8], PINS[mode])}
    meta = json.loads((roots[8] / "results.json").read_bytes())
    if (meta["git"] != ["0634cc0924085f8e64d8fe0ba27fe806a25b8b4c", False]
            or meta["mode"] != mode or meta["protocol"] != source.PROTOCOL_SHA256):
        raise ValueError("Unexpected V8 archive")
    for i, field in enumerate(("fourth", "fifth", "sixth", "source"), 4):
        hashes[i] = keys.archive(roots[i], meta[field + "_sha256"])
    info = json.loads((roots[5] / "results.json").read_bytes())
    return roots, hashes, info["farms"]


def read(roots, farm, split, ref, temperature):
    columns = {4: ("direct", "LUG"), 5: (), 6: ("response",), 7: ("selective",), 8: ("calibrated",)}
    power = {}
    for i, fields in columns.items():
        with np.load(roots[i] / farm / f"{split}.npz") as stored:
            for key in ("issue", "turbines"):
                np.testing.assert_array_equal(ref[key], stored[key])
            for key in fields:
                power[key] = stored[key].astype(float)
            if i == 5:
                raw = stored["LUG"].astype(float) ** (1 / np.asarray(temperature)[:, None])
                weather = (raw[..., 2] - raw[..., 0]) / raw.sum(axis=-1)
            if i == 7:
                cells = stored["cells"].astype(int)
    shape = (len(ref["issue"]), 5, 4)
    for array in [*power.values(), cells, weather]:
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError("Unaligned model inputs")
    if cells.min() < 0 or cells.max() >= 3240 or not np.isfinite(ref["truth"]).all():
        raise ValueError("Invalid cell or development key")
    return power, cells, weather


def run(logs, mode, work):
    roots, hashes, weather_info = inputs(logs, mode)
    summary = {}
    for farm, (_, rated) in keys.FARMS.items():
        folder = work / farm
        folder.mkdir()
        with np.load(roots[7] / farm / "policy.npz") as old, np.load(roots[8] / farm / "policy.npz") as new:
            policy = model.prior(old["table_response"], new["value"], old["forced"], rated)
            selective = old["selective"]
        temperature = weather_info[farm]["temperatures"]["LUG"]
        summary[farm] = {}
        for split in ("V1", "V2"):
            ref = keys.references(ROOT, logs / "X2/x2_91d4d20/a/A/keys", farm, split, mode == "smoke")
            issue = ref["issue"]
            np.testing.assert_array_equal(data.availability(ref["times"])[:, -1], issue + 5 * data.HOUR)
            power, cells, weather = read(roots, farm, split, ref, temperature)
            baseline = power["direct"]
            np.testing.assert_allclose(power["selective"], baseline + selective[cells], rtol=0, atol=1e-9)
            error = ref["truth"][:, None, :].astype(float) - baseline
            actions, drift = model.replay(issue, error, cells, weather, policy, rated)
            updated = {k: baseline + v for k, v in actions.items()}
            summary[farm][split] = model.score(issue, ref["truth"], {**power, **updated})
            np.savez(folder / f"{split}.npz", issue=issue, turbines=ref["turbines"], drift=drift, **updated)
            print(farm, split, len(issue), summary[farm][split]["mae"]["dynamic"], flush=True)
    return dict(git=source.git_identity(), numpy=np.__version__, mode=mode, inputs=hashes,
                protocol=source.PROTOCOL_SHA256, seed=model.v2.SEED, farms=summary,
                decisions=model.decisions(summary, mode == "smoke"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=list(PINS), required=True)
    args = parser.parse_args()
    logs = args.logs.resolve(strict=True)
    dest = logs / "paired_gain_v9" / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".run-") as tmp:
        work = Path(tmp)
        result = run(logs, args.mode, work)
        (work / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        manifest = {p.relative_to(work).as_posix(): data.file_sha(p) for p in work.rglob("*") if p.is_file()}
        (work / "sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        work.rename(dest)
    print(dest, result["decisions"])


if __name__ == "__main__":
    main()
