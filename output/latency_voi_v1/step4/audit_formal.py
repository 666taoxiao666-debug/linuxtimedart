"""Recompute the frozen Step 4 decision from retrieved sums. Run with Python and NumPy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT.parents[2] / "configs/latency_voi_step4_protocol.json"
FARMS = ("Kelmarsh", "Penmanshiel", "HoT")
WINDOWS = (168, 504)


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_files():
    manifest = {}
    for line in (ROOT / "SHA256SUMS.retrieve").read_text("ascii").splitlines():
        sha, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT) and name not in manifest, name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, name)
        manifest[name] = sha
    require(len(manifest) == 27, "Incomplete retrieval")
    for mode in ("smoke", "formal"):
        root = ROOT / mode
        done = read(root / "completed.json")
        registry = read(root / "registry.json")
        require(done["status"] == "COMPLETED", mode)
        for filename in ("registry", "results"):
            require(done[filename + "_sha256"] == manifest[f"{mode}/{filename}.json"], filename)
        for name, sha in manifest.items():
            if name.startswith(mode + "/") and Path(name).name not in ("registry.json", "completed.json"):
                require(registry[name.split("/", 1)[1]] == sha, name)
    formal = ROOT / "formal"
    freeze = read(formal / "freeze.json")
    identity = freeze["identity"]
    protocol_sha = hashlib.sha256(PROTOCOL.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    require(identity["protocol"] == protocol_sha and
            identity["parent"]["commit"] == "0a01beba8de8366ce6f3ebc05c8875904d3a3e0e", "Identity")
    for name in ("selected.json", "accept_launch.json"):
        seal = read(formal / name)
        require(seal["freeze_sha256"] == manifest["formal/freeze.json"], name)
    for name, sha in freeze["receipts"].items():
        require(manifest["formal/" + name] == sha, name)
    for path in ("smoke/completed", "formal/launch", "formal/accept_launch", "formal/selected", "formal/completed"):
        require(read(ROOT / (path + ".json"))["identity"] == identity, path)
    return freeze


def packet(split, window, farm, expected, spec):
    with np.load(ROOT / f"formal/issued_intervals/{split}/w{window}/{farm}/paired.npz") as z:
        for name in ("arms", "metrics", "backbones"):
            labels = spec["axes"] if name == "backbones" else spec["evaluation"]
            require(z[name].tolist() == labels[name], name)
        issue, count, sums = (z[k] for k in ("issue", "count", "sums"))
    valid = count > 0
    require(np.isin(count, (0, 15)).all() and valid.sum() == expected["n"], farm)
    require(np.all(np.diff(issue) == 3600 * 10**9) and count.shape == (len(issue), 4), farm)
    require(hashlib.sha256(valid.tobytes()).hexdigest() == expected["support_digest"], farm)
    require(np.isfinite(sums).all() and (sums[~valid] == 0).all(), farm)
    means = sums[valid].sum(axis=0) / count.sum()
    np.testing.assert_allclose(means, expected["means"], rtol=1e-12, atol=1e-10)
    return issue, count.sum(axis=1), sums.sum(axis=1), means


def resample(issue, count, sums, by_day):
    # Draw UTC days or valid source issues directly. One draw serves every arm and backbone.
    if by_day:
        idx = issue // 86_400_000_000_000
        idx = idx - idx[0]
        counts = np.bincount(idx, weights=count)
        values = np.zeros((len(counts), *sums.shape[1:]))
        np.add.at(values, idx, sums)
        block = 7
        require(np.count_nonzero(counts) >= 35, "Insufficient populated days")
    else:
        counts, values = count[count > 0], sums[count > 0]
        block = 8
        require(len(counts) >= 40, "Insufficient scored issues")
    rng = np.random.default_rng(2024)
    draws = []
    n = len(counts)
    for _ in range(2000):
        starts = rng.integers(n, size=(n + block - 1) // block)
        sample = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        freq = np.bincount(sample, minlength=n)
        denom = freq @ counts
        if denom:
            draws.append(np.einsum("i,ibam->bam", freq, values) / denom)
    return np.asarray(draws)


def audit():
    freeze = verify_files()
    spec = read(PROTOCOL)
    directory = ROOT / "formal"
    candidates = read(directory / "v1_candidates.json")
    errors = []
    scores, coverage, supports = {}, {}, {}
    for w in WINDOWS:
        rows = []
        for farm in FARMS:
            row = candidates["windows"][str(w)][farm]
            issue, count, _, means = packet("V1", w, farm, row, spec)
            dates = (issue.tobytes(), row["support_digest"])
            require(supports.setdefault(farm, dates) == dates, "V1 keys differ")
            errors.append(np.abs(means - row["means"]).max(axis=(0, 1)))
            rows.extend(means[:, 0, :2])
        rows = np.array(rows)
        scores[w], coverage[w] = rows[:, 0], abs(rows[:, 1] - .90)
    switch = scores[168].mean() - scores[504].mean() > 1e-8 and coverage[504].mean() <= coverage[168].mean() + 1e-8
    chosen = 504 if switch else 168
    results = read(directory / "results.json")
    require(chosen == candidates["selected"] == freeze["window"] == results["window"], "Selection differs")
    comparisons = spec["evaluation"]["arms"]
    ci_errors, farms = [], {}
    for farm in FARMS:
        report = results["farms"][farm]
        issue, count, sums, means = packet("V2", chosen, farm, report, spec)
        errors.append(np.abs(means - report["means"]).max(axis=(0, 1)))
        guards = abs(means[:, :1, 1] - .9) <= np.maximum(.015, abs(means[:, :, 1] - .9)) + 1e-8
        contrasts = {}
        for mode in ("days7", "issues8"):
            draws = resample(issue, count, sums[..., :2], mode == "days7")
            raw_is = draws[..., 0]
            draws[..., 1] = abs(draws[..., 1] - .9)
            delta = draws - draws[:, :, :1]
            bounds = np.quantile(delta, [.025, .975], axis=0)
            for j, control in enumerate(comparisons[1:], 1):
                ref = report["contrasts"][control]
                require(ref[mode]["valid_draws"] == len(draws) >= 1950, mode)
                ci_errors.append(float(np.max(np.abs(bounds[:, :, j] - ref[mode]["bounds"]))))
                if mode == "days7":
                    passed = (guards[:, j] & (bounds[0, :, j, 0] > 0)).tolist()
                    require(passed == ref["pass_by_backbone"], control)
                    contrasts[control] = dict(gain=(means[:, j, 0] - means[:, 0, 0]).tolist(),
                                              lower=bounds[0, :, j, 0].tolist(), guard=guards[:, j].tolist(),
                                              passed=passed)
            if mode == "days7":
                equal_lower = np.quantile(raw_is - raw_is[:, :, -1:], .025, axis=0)
                full_vs_local = np.quantile(raw_is[:, :, 1] - raw_is[:, :, 2], [.025, .975], axis=0)
        passed = all(all(contrasts[k]["passed"]) for k in spec["evaluation"]["primary"])
        require(passed == report["pass"], farm)
        farms[farm] = dict(n=report["n"], passed=passed, contrasts=contrasts,
                           equal_hit=means[:, -1, 1].tolist(), equal_IS=means[:, -1, 0].tolist(),
                           posthoc_control_minus_equal_days7_lower=equal_lower.tolist(),
                           posthoc_local_minus_step2b_full_days7_ci=full_vs_local.tolist())
    require(max(ci_errors) < 1e-10, "Confidence interval mismatch")
    gate = "PASS" if sum(f["passed"] for f in farms.values()) >= 2 else "NEGATIVE"
    require(gate == results["gate"] == read(directory / "completed.json")["gate"], "Gate differs")
    max_error = np.max(errors, axis=0)
    return dict(status="VERIFIED", gate=gate, source_files=27, paired_files=9, bootstrap_draws_per_method=2000,
                window=chosen, v1_IS={w: float(v.mean()) for w, v in scores.items()},
                v1_mean_abs_coverage_error={w: float(v.mean()) for w, v in coverage.items()},
                v1_lower_IS_at_504=int(sum(scores[504] < scores[168])), backbones=results["backbones"],
                arms=comparisons, max_abs_mean_difference=float(max_error.max()),
                max_abs_mean_difference_by_metric=dict(zip(results["metrics"], max_error.tolist())),
                max_abs_ci_difference=max(ci_errors), farms=farms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    dest = parser.parse_args().output
    result = json.dumps(audit(), indent=2, allow_nan=False) + "\n"
    if dest:
        dest.write_bytes(result.encode("utf-8"))
    else:
        print(result, end="")
