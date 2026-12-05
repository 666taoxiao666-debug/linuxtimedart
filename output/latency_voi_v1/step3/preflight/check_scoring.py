"""Check the yearly scorer against the original bootstrap on development archives and a two-year fixture."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

STAGE = Path(__file__).resolve().parents[1]
ROOT = STAGE.parents[2]
sys.path.insert(0, str(STAGE))
sys.path.insert(0, str(ROOT))
import score_years as yearly
from scripts import latency_voi_step2b_lib as original


def main():
    formal = STAGE.parent / "step2b/formal"
    registry = json.loads((formal / "v1_registry.json").read_bytes())
    spec = json.loads((ROOT / "configs/latency_voi_step2b_protocol.json").read_bytes())
    expected = json.loads((formal / "select_m30-l30.json").read_bytes())["farms"]
    bootstrap = dict(primary_days=7, sensitivity_issues=8, min_populated_days=35, min_distinct_issues=40,
                     seed=2024, replicates=2000, ci=[0.025, 0.975])
    report = {}
    for farm, edges in spec["axes"]["utc_edges"].items():
        name = f"issued_intervals/V1/m30-l30/{farm}/paired.npz"
        path = formal / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != registry[name]:
            raise ValueError(f"{farm}: incorrect source packet")
        with np.load(path, allow_pickle=False) as z:
            mask = z["count"] > 0
            legacy, _ = original.inference(z["issue"], z["sums"] / 15, mask, bootstrap)
        output = yearly.summarize([yearly.load_packet(path, *edges[:2])])
        mean_error = float(np.abs(np.array(output["means"]) - np.array(expected[farm]["means"])[..., :2]).max())
        ci_error = 0.
        for key in ("days7", "issues8"):
            ci = np.array(output[key]["gain_ci"])
            for j, arm in enumerate(yearly.ARMS[1:]):
                ref = legacy[arm][key]
                if ref["valid_draws"] != output[key]["draws"]:
                    raise ValueError(f"{farm}/{key}: draw count differs")
                ci_error = max(ci_error, float(np.abs(ci[:, :, j] - np.array(ref["bounds"])[..., 0]).max()))
        if max(mean_error, ci_error) > 1e-10 or expected[farm]["n"] != output["scored"][0]:
            raise ValueError(f"{farm}: scoring parity failed")
        report[farm] = dict(scored=output["scored"][0], paired_sha256=digest,
                            max_mean_diff=mean_error, max_ci_diff=ci_error)
    # Unequal observation counts and opposite effects distinguish equal-year from pooled weighting.
    packets = []
    for per_hour, gain in ((60, 1.), (15, -0.5)):
        n = 42 * 24
        counts = np.full(n, per_hour, dtype=int)
        means = np.ones((2, 7, 2))
        means[:, 1:, 0] += gain
        means[:, :, 1] = 0.9
        packets.append((np.arange(n) * yearly.HOUR, counts, counts[:, None, None, None] * means))
    combined = yearly.summarize(packets)
    if not np.allclose(combined["gain"], 0.25) or combined["status"] != "PASS":
        raise ValueError("Unequal sample counts changed the equal-year weighting")
    for kind in ("days7", "issues8"):
        if combined[kind]["draws"] != 2000 or not np.allclose(combined[kind]["gain_ci"], 0.25):
            raise ValueError("Cross-year bootstrap mixed observations across years")
    insufficient = yearly.summarize([packets[0], tuple(v[:8] for v in packets[1])])
    if insufficient["status"] != "INSUFFICIENT":
        raise ValueError("A short year was silently dropped")
    print(json.dumps(dict(status="PASS", split="V1", farms=report, equal_year_fixture_gain=0.25,
                          short_year_fixture=insufficient["status"]), indent=2))


if __name__ == "__main__":
    main()
