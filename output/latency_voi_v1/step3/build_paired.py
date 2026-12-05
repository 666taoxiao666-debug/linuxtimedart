"""Rebuild the Step 2b paired packet from issued bounds and original farm-level observations."""

import argparse
import json
from pathlib import Path

import numpy as np

from score_years import ARMS, BACKBONES, METRICS, YEARS


def metrics(bounds, truth, capacity):
    lo, hi = bounds[..., 0], bounds[..., 1]
    issued = np.isfinite(lo) & np.isfinite(hi)
    if (np.isnan(lo) != np.isnan(hi)).any() or np.isinf(bounds).any() or (lo[issued] > hi[issued]).any():
        raise ValueError("Invalid issued interval")
    width = hi - lo
    score = width + 20 * (np.maximum(lo - truth, 0) + np.maximum(truth - hi, 0))
    return np.stack([score / capacity, (lo <= truth) & (truth <= hi), width / capacity, score, width], -1)


def build(new_dir, old_dir, split, farm):
    new_split, old_split = new_dir / split, old_dir / split
    with np.load(new_split / farm / "requests.npz", allow_pickle=False) as new, np.load(
        old_split / farm / "requests.npz", allow_pickle=False
    ) as old:
        for name in ("issue", "roster", "units", "capacity", "available", "truth"):
            if not np.array_equal(new[name], old[name], equal_nan=True):
                raise ValueError(f"{farm}: inconsistent {name}")
        issue, truth, capacity = new["issue"], new["truth"], new["capacity"][:, None]
        issued = old["issued"]
        if issued.dtype != np.bool_ or not np.array_equal(issued, new["step2_issued"]):
            raise ValueError("Step 2 forecast keys differ")
    valid = issued & np.isfinite(truth)
    if valid.shape != (len(issue), 4) or (np.broadcast_to(capacity, valid.shape)[valid] <= 0).any():
        raise ValueError("Incorrect capacity or target shape")
    capacity = np.maximum(1, capacity)
    sums = np.zeros((*valid.shape, len(BACKBONES), len(ARMS), len(METRICS)))
    for b, backbone in enumerate(BACKBONES):
        for seed in (2024, 2025, 2026):
            for delay in (6, 9, 12, 15, 18):
                old_metrics = []
                for info in ("LG", "LUG"):
                    path = old_split / farm / "b3-k80-w128" / f"{backbone}_{seed}_{info}_d{delay}.npz"
                    with np.load(path, allow_pickle=False) as z:
                        bounds = z["bounds"][:, :, 0, 1]
                    if bounds.shape != (*valid.shape, 2) or not np.array_equal(np.isfinite(bounds).all(-1), issued):
                        raise ValueError(f"{path}: old control support differs")
                    old_metrics.append(metrics(bounds, truth, capacity))
                path = new_split / "m30-l30" / farm / f"{backbone}_{seed}_d{delay}.npz"
                with np.load(path, allow_pickle=False) as z:
                    bounds = z["bounds"][:, :, :, 1]
                if bounds.shape != (*valid.shape, 4, 2):
                    raise ValueError(f"{path}: unexpected bounds dimensions")
                valid &= np.isfinite(bounds).all(axis=(-2, -1))
                full, lg, lug, parent = [metrics(bounds[:, :, j], truth, capacity) for j in range(4)]
                a, b_control = old_metrics
                values = np.stack([full, (a + b_control) / 2, lg, lug, parent, a, b_control], axis=2)
                sums[:, :, b] += values
    sums[~valid] = 0
    if not np.isfinite(sums).all():
        raise ValueError("Incomplete metric on common support")
    return dict(issue=issue, sums=sums, count=valid.astype(np.int32) * 15,
                arms=ARMS, backbones=BACKBONES, metrics=METRICS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-issued", type=Path, required=True)
    parser.add_argument("--old-issued", type=Path, required=True)
    parser.add_argument("--case", choices=[f"{f}_{y}" for f, ys in YEARS.items() for y in ys])
    parser.add_argument("--rehearse-v1", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rehearse_v1:
        if args.case or args.output:
            parser.error("V1 rehearsal compares in memory")
        report = {}
        for farm in YEARS:
            packet = build(args.new_issued, args.old_issued, "V1", farm)
            name = args.new_issued / "V1/m30-l30" / farm / "paired.npz"
            with np.load(name, allow_pickle=False) as ref:
                for field in ("count", "issue", "backbones", "arms", "metrics"):
                    if not np.array_equal(packet[field], ref[field]):
                        raise ValueError(f"{farm}: {field} differs")
                error = float(np.max(np.abs(packet["sums"] - ref["sums"])))
                if not np.allclose(packet["sums"], ref["sums"], rtol=2e-15, atol=1e-12):
                    raise ValueError(f"{farm}: interval metrics differ")
            report[farm] = dict(scored=int(np.count_nonzero(packet["count"])), max_sum_diff=error)
        print(json.dumps(dict(status="PASS", split="V1", farms=report), indent=2))
    else:
        if not args.case or not args.output:
            parser.error("Both --case and --output are required")
        farm, _ = args.case.rsplit("_", 1)
        packet = build(args.new_issued, args.old_issued, args.case, farm)
        target = args.output / args.case / "paired.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        import tempfile
        import os
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            name = Path(temp.name)
        try:
            with name.open("wb") as stream:
                np.savez(stream, **packet)
            os.link(name, target)
        finally:
            name.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
