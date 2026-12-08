"""Verify a recovered Step 5 phase, including every mean, contrast, curve, CI and gate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(p):
    return json.loads(p.read_bytes())


def draws(t, counts, sums, daily):
    if daily:
        idx = (t - t[0] // 86400000000000 * 86400000000000) // 86400000000000
        c = np.bincount(idx, weights=counts)
        v = np.zeros((len(c), *sums.shape[1:]))
        np.add.at(v, idx, sums)
        block, minimum = 7, 35
    else:
        c, v = counts[counts > 0], sums[counts > 0]
        block, minimum = 8, 40
    if np.count_nonzero(c) < minimum:
        return None
    rng = np.random.default_rng(2024)
    n = len(c)
    means = []
    for _ in range(0, 2000, 50):
        starts = rng.integers(n, size=(50, (n + block - 1) // block))
        ix = ((starts[..., None] + np.arange(block)) % n).reshape(50, -1)[:, :n]
        freq = np.stack([np.bincount(row, minlength=n) for row in ix])
        den = freq @ c
        keep = den > 0
        values = freq[keep] @ v.reshape(n, -1) / den[keep, None]
        means.extend(values.reshape((-1,) + sums.shape[1:]))
    return np.asarray(means)


def audit_case(root):
    published = read(root / "results.json")
    with np.load(root / "paired.npz", allow_pickle=False) as z:
        t, c, v = (z[k] for k in ("issue", "counts", "sums"))
        check(np.array_equal(c, z["valid"].sum(axis=1)) and np.isfinite(v).all(), "Counts/finite")
        arms = z["arms"].tolist()
        check(arms == published.get("arms", arms), "Arms")
    check(c.sum() == published["keys"], "Count")
    if c.sum() == 0:
        check(published["gate"] is None, "Empty gate")
        return None
    def extend(x):
        return np.concatenate((x, x.mean(axis=2, keepdims=True)), axis=2)
    point = extend((v.sum(axis=0) / c.sum())[None])
    np.testing.assert_allclose(point[0], published["means"], atol=2e-11)
    outputs = {"mean": point}
    for key, daily in (("days7", True), ("issues8", False)):
        d = draws(t, c, v, daily)
        outputs[key] = extend(d) if d is not None and len(d) >= 1950 else None
        check(published["draws"][key] == (0 if d is None else len(d)), key)
    def verify(row, fn):
        interval = None
        for k, x in outputs.items():
            if x is None:
                check(row[k] is None, k)
                continue
            transformed = fn(x)
            actual = transformed[0] if k == "mean" else np.quantile(transformed, [.025, .975], axis=0)
            np.testing.assert_allclose(actual, row[k], rtol=1e-10, atol=2e-11)
            if k == "days7":
                interval = actual
        return interval
    station = lambda x: x[..., arms.index("LG"), :2] - x[..., arms.index("LUG"), :2]
    verify(published["curves"]["station"], station)
    verify(published["curves"]["incremental_station"], lambda x: station(x) - station(x)[:, :, :1])
    verify(published["curves"]["delay"], lambda x: x[..., :2] - x[:, :, :1, :, :2])
    flags = [[] for _ in range(point.shape[1])]
    for candidate in ("full", "pre_equal", "pre_static"):
        if candidate not in arms:
            continue
        for control in arms:
            if control == candidate:
                continue
            a, b = arms.index(control), arms.index(candidate)
            interval = verify(published["contrasts"][control + "-" + candidate], lambda x: x[..., a, :] - x[..., b, :])
            if candidate == "pre_static" and control in ("post_equal", "pre_equal", "LUG", "full", "local_conformal"):
                for i, row in enumerate(flags):
                    err = np.abs(point[0, i, -1, :, 3] - .9)
                    row.append(False if err[b] > max(.015, err[a]) + 1e-8 else
                               None if interval is None else bool(interval[0, i, -1, 2] > 0))
    flags = [False if False in row else None if None in row else True for row in flags if row]
    gate = False if False in flags else True if flags and None not in flags else None
    check(flags == published["pass_by_backbone"] and gate == published["gate"], "Decision")
    return gate


def audit(phase):
    done = read(phase / "completed.json")
    check(done["status"] == "COMPLETED", "Completion")
    for name, digest in done["files"].items():
        check(hashlib.sha256((phase / name).read_bytes()).hexdigest() == digest, name)
    farms = {p: audit_case(phase / p) for p in done["farms"]}
    check(farms == done["farms"], "Farm gates")
    if phase.name == "accept":
        yes = sum(x is True for x in farms.values())
        unknown = sum(x is None for x in farms.values())
        check(done["gate"] == ("PASS" if yes >= 2 else "NEGATIVE" if yes + unknown < 2 else "INSUFFICIENT"),
              "Overall gate")
    return dict(gate=done["gate"], farms=farms, verified_files=len(done["files"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", type=Path)
    print(json.dumps(audit(parser.parse_args().phase), indent=2))
