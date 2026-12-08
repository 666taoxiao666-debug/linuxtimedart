"""Verify the retrieved Step 3 receipts and independently bootstrap the issued paired sums."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def resample(packet, daily, rng):
    issue, count, numer = packet
    if daily:
        index = issue // 86_400_000_000_000
        index -= index[0]
        n = index[-1] + 1
        weights = np.bincount(index, weights=count, minlength=n)
        sums = np.zeros((n, *numer.shape[1:]))
        np.add.at(sums, index, numer)
        block = 7
        assert np.count_nonzero(weights) >= 35
    else:
        weights, sums = count[count > 0], numer[count > 0]
        n, block = len(weights), 8
        assert n >= 40
    samples = []
    for _ in range(2000):
        starts = rng.integers(n, size=(n + block - 1) // block)
        indices = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        frequency = np.bincount(indices, minlength=n)
        denom = frequency @ weights
        samples.append(np.einsum("i,ijk->jk", frequency, sums) / denom)
    return np.asarray(samples)


def audit(root):
    files = {}
    for line in (root / "SHA256SUMS.retrieve").read_text().splitlines():
        sha, name = line.split("  ", 1)
        if Path(name).is_absolute() or ".." in Path(name).parts or name in files:
            raise ValueError("Unexpected retrieve path")
        assert digest(root / name) == sha, name
        files[name] = sha
    done = read(root / "completed.json")
    results = read(root / "results.json")
    assert done["results_sha256"] == files["results.json"]
    assert done["launch_sha256"] == files["launch.json"]
    assert done["status"] == "COMPLETED"
    year_data, counts = {}, {}
    for key, sha in done["cases_sha256"].items():
        assert files[key + "/completed.json"] == sha
        receipt = read(root / key / "completed.json")
        assert files[key + "/files.json"] == receipt["files_sha256"]
        inventories = read(root / key / "files.json")
        assert all(inventories[name] == value for name, value in files.items() if name in inventories)
        assert files[key + "/paired.npz"] == receipt["paired_sha256"] == results["sha256"][key]
        with np.load(root / key / "paired.npz", allow_pickle=False) as z:
            assert z["arms"].tolist() == ["full", "pool", "LG", "LUG", "parent", "old_LG", "old_LUG"]
            assert z["backbones"].tolist() == ["LightGBM", "TSMixer"]
            assert np.isin(z["count"], [0, 15]).all()
            n = z["count"].sum(axis=1)
            sums = z["sums"].sum(axis=1)
            assert np.count_nonzero(z["count"]) == receipt["scored"]
            year_data[key] = z["issue"], n, sums
            counts[key] = receipt["scored"]
    cases = {"Kelmarsh": ["Kelmarsh_2022"], "Penmanshiel": ["Penmanshiel_2021"], "HoT": ["HoT_2024", "HoT_2025"]}
    errors = []
    checks = []
    for label, keys in [*((k, [k]) for k in year_data), *cases.items()]:
        target = results["years"][label] if label in year_data else results["farms"][label]
        means = np.mean([year_data[k][2].sum(axis=0) / year_data[k][1].sum() for k in keys], axis=0)
        errors.append(float(np.abs(means[..., :2] - target["means"]).max()))
        gain = means[:, 1:, 0] - means[:, :1, 0]
        errors.append(float(np.abs(gain - target["gain"]).max()))
        coverage = np.abs(means[..., 1] - 0.90)
        guard = coverage[:, :1] <= np.maximum(0.015, coverage[:, 1:]) + 1e-8
        assert np.array_equal(guard, target["coverage_ok"])
        for daily, mode in ((True, "days7"), (False, "issues8")):
            rng = np.random.default_rng(2024)
            boot = []
            for k in keys:
                issue, n, amounts = year_data[k]
                boot.append(resample((issue, n, amounts[..., 0]), daily, rng))
            avg = np.mean(boot, axis=0)
            bounds = np.quantile(avg[..., 1:] - avg[..., :1], [0.025, 0.975], axis=0)
            errors.append(float(np.abs(bounds - target[mode]["gain_ci"]).max()))
            assert target[mode]["draws"] == len(avg)
            if daily:
                passed = np.all(guard[:, :2]) and np.all(bounds[0, :, :2] > 0)
                assert target["status"] == ("PASS" if passed else "NEGATIVE")
                if label in cases:
                    checks.append(passed)
    assert max(errors) < 1e-10
    gate = "PASS" if sum(checks) >= 2 else "NEGATIVE"
    assert gate == results["gate"] == done["gate"]
    return dict(status="VERIFIED", gate=gate, matched_sha256=len(files), scored=counts,
                bootstrap_replicates=2000, max_abs_difference=max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive), indent=2))
