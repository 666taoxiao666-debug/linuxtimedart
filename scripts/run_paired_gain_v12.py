"""Autonomous V1 selection followed by frozen V2 replay on verified development inputs."""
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
from scripts import paired_gain_v12 as model

PIN = {"smoke": "5a9752f0e87c36c82b81dce16906edfb3e08ee679af770a8aa2c0b30512decc9",
       "dev": "51d9456abf992134b44687b22ef482df551727e771f8d87e7be8d62c253efd7a"}


def run(logs, mode, work):
    roots, hashes, info = prior.inputs(logs, mode)
    roots[11] = logs / "paired_gain_v11" / mode
    hashes[11] = prior.keys.archive(roots[11], PIN[mode])
    meta = json.loads((roots[11] / "results.json").read_bytes())
    prior.keys.check(meta["git"] == ["6693971f1dd3addfd26876cb63aca34d0140d289", False], "V11 identity")
    for i in (9, 10):
        roots[i] = logs / f"paired_gain_v{i}" / mode
        hashes[i] = prior.keys.archive(roots[i], meta["inputs"][str(i)]["sha256"])
    prior.keys.check(all(hashes[i] == meta["inputs"][str(i)] for i in range(4, 11)), "pins")
    summary = {farm: {} for farm in prior.keys.FARMS}
    mature = {}
    protocol = json.loads(prior.source.PROTOCOL.read_bytes())
    registry = json.loads((ROOT / "output/x2/x2_0f24875/a/A/registry.json").read_bytes())
    selected = "v11"
    for split in ("V1", "V2"):
        for farm, (_, rated) in prior.keys.FARMS.items():
            folder = work / farm
            folder.mkdir(exist_ok=True)
            keys = logs / "X2/x2_91d4d20/a/A/keys"
            name = f"{farm}_{split}.npz"
            prior.data.verified(keys / name, registry["A/keys/" + name])
            ref = prior.keys.references(ROOT, keys, farm, split, mode == "smoke")
            issue = ref["issue"]
            np.testing.assert_array_equal(prior.data.availability(ref["times"])[:, -1], issue + 5 * prior.data.HOUR)
            temperature = info[farm]["temperatures"]
            power, cells, _ = prior.read(roots, farm, split, ref, temperature["LUG"])
            with np.load(roots[5] / farm / f"{split}.npz") as z:
                probabilities = {}
                for key in ("L", "LU", "LG", "LUG"):
                    p = z[key].astype(float) ** (1. / np.array(temperature[key])[:, None])
                    probabilities[key] = p / p.sum(axis=-1, keepdims=True)
                label = z["labels"]
            with np.load(roots[7] / farm / "policy.npz") as old, np.load(roots[8] / farm / "policy.npz") as new:
                reverse = prior.model.prior(old["table_response"], new["value"], -old["forced"], rated)
            for version in (9, 10, 11):
                with np.load(roots[version] / farm / f"{split}.npz") as z:
                    for k in ("issue", "turbines"):
                        np.testing.assert_array_equal(ref[k], z[k])
                    power[f"v{version}"] = z["dynamic"]
                    if version == 11:
                        original, forced = z["utility"], z["forced"]
            flipped = model.reverse(ref, power["direct"], cells, probabilities["LUG"], label, reverse, rated)
            new = model.replay(ref, power["direct"], power["LUG"], cells, probabilities,
                               -reverse[2][cells], original, flipped, rated)
            np.testing.assert_array_equal(new["v11"], power["v11"])
            np.testing.assert_array_equal(new["v11_force"], forced)
            if split == "V1":
                edge = protocol["farms"][farm]["utc_edges"][2]
                cutoff = np.datetime64(edge, "ns").astype(np.int64)
                mature[farm] = model.mature_selection(ref, new, cutoff)
            else:
                prior.keys.check(issue.min() >= mature[farm]["cutoff"], "selection cutoff")
            prior.keys.check(all(np.isfinite(v).all() for v in [*new.values(), flipped]), "finite forecasts")
            summary[farm][split] = model.score(issue, ref["truth"], {**power, **new}, selected)
            np.savez(folder / f"{split}.npz", issue=issue, turbines=ref["turbines"], reverse=flipped, **new)
            print(split, farm, {k: round(summary[farm][split]["mae"][k], 4) for k in model.ARMS}, flush=True)
        if split == "V1":
            selection = model.screen(mature)
            selection["eligible"] = mature
            selected = selection["selected"]
            (work / "selection.json").write_text(json.dumps(selection, indent=2, allow_nan=False), encoding="utf-8")
            print("V1 selected", selected, flush=True)
    return dict(git=prior.source.git_identity(), numpy=np.__version__, mode=mode, inputs=hashes,
                protocol=prior.source.PROTOCOL_SHA256, seed=prior.model.v2.SEED, farms=summary,
                selection=selection, decisions=model.verdict(summary, selected) if mode == "dev" else {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mode", choices=list(PIN), required=True)
    args = parser.parse_args()
    logs = args.logs.resolve(strict=True)
    dest = logs / "paired_gain_v12_r1" / args.mode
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
