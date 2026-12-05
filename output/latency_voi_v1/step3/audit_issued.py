"""Verify full server inventories and spot-check paired sums directly against issued intervals."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(2 ** 20), b""):
            result.update(block)
    return result.hexdigest()


def verify(root, case):
    farm = case.rsplit("_", 1)[0]
    directory = root / case
    inventory = json.loads((directory / "files.json").read_bytes())
    for name, expected in inventory.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha(path) != expected:
            raise ValueError(f"Server archive differs: {name}")
    with np.load(directory / "paired.npz", allow_pickle=False) as z:
        eligible = np.argwhere(z["count"] == 15)
        ix, h = eligible[np.linspace(0, len(eligible) - 1, 64, dtype=int)].T
        recorded = z["sums"][ix, h]
        backs = z["backbones"].tolist()
    with np.load(root / "issued_new" / case / farm / "requests.npz", allow_pickle=False) as z:
        truth, capacity = z["truth"][ix, h], z["capacity"][ix]
    def measure(interval):
        lower, upper = interval.T
        width = upper - lower
        penalty = np.where(truth < lower, lower - truth, np.where(truth > upper, truth - upper, 0.))
        score = width + 20 * penalty
        return np.column_stack((score / capacity, (truth >= lower) & (truth <= upper), width / capacity, score, width))
    sums = np.zeros_like(recorded)
    for b, backbone in enumerate(backs):
        for seed in (2024, 2025, 2026):
            for delay in (6, 9, 12, 15, 18):
                new = root / "issued_new" / case / "m30-l30" / farm / f"{backbone}_{seed}_d{delay}.npz"
                with np.load(new, allow_pickle=False) as z:
                    bounds = z["bounds"][ix, h, :, 1]
                arms = [measure(bounds[:, j]) for j in range(4)]
                old = []
                for info in ("LG", "LUG"):
                    path = root / "issued_old" / case / farm / "b3-k80-w128" / f"{backbone}_{seed}_{info}_d{delay}.npz"
                    with np.load(path, allow_pickle=False) as z:
                        old.append(measure(z["bounds"][ix, h, 0, 1]))
                arms.insert(1, (old[0] + old[1]) / 2)
                sums[:, b] += np.stack(arms + old, axis=1)
    if not np.allclose(sums, recorded, rtol=1e-13, atol=1e-12):
        raise ValueError(f"{case}: raw interval scores differ from paired archive")
    return dict(hashes_checked=len(inventory), sampled_issue_horizon=len(ix),
                max_abs_normalized_IS_sum_diff=float(np.abs(sums[..., 0] - recorded[..., 0]).max()))


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    cases = json.loads((root / "completed.json").read_bytes())["cases"]
    print(json.dumps({case: verify(root, case) for case in cases}, indent=2))
