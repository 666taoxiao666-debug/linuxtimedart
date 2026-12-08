import numpy as np
import pytest

from scripts import latency_voi_step5_lib as L
from scripts import run_latency_voi_step5 as R


def test_tail_costs_and_pool_are_policy_scores():
    y = np.array([[0., 100.]])
    b = np.array([[[10., 20.], [70., 80.]]])
    valid = np.ones_like(y, bool)
    scores = L.score(b, y, np.array([100.]), valid)[0]
    np.testing.assert_allclose(scores, [.11, .20, 6.2, 0., .20])
    other = b - 100
    sources = np.stack([b, b, b], axis=2)
    pool = R.deposited_scores(sources, [b, other], y, np.array([100.]), valid)[5]
    np.testing.assert_allclose(pool, (L.score(b, y, np.array([100.]), valid) +
                                      L.score(other, y, np.array([100.]), valid)) / 2)
    assert not np.allclose(pool, L.score((b + other) / 2, y, np.array([100.]), valid))


def test_weight_uses_only_mature_oof_joint_rows():
    issue = np.repeat(np.arange(30), 2)
    pts = np.broadcast_to([0., 20.], (60, 1, 2)).copy()
    seg = dict(issue=issue, due=(issue + 1)[:, None], y=np.full((60, 1), 5.))
    seg["y"][issue >= 25] = 5000
    segments = dict(B2=seg, B3=seg, V1=None)
    points = dict(B2=pts, B3=pts)
    got = L.static_weight(segments, points, 25, 100.)
    assert got["weight_LUG"] == pytest.approx(.25)
    assert got["keys"] == 50
    pts[::2] = np.nan
    assert L.static_weight(segments, points, 25, 100.)["weight_LUG"] == .5


def test_feedback_only_at_due_and_fixed_weight_bounds():
    issue = np.arange(30)
    q = np.broadcast_to(np.arange(51.), (2, 30, 51)).copy()
    q[1] += 10
    y = np.full(30, 22.)
    due = issue + 5
    def replay(y):
        return L.calibrated(issue, due, y, q, issue != 3, [.25, 0., 1.])
    a = replay(y)
    y[0] = -500.
    b = replay(y)
    np.testing.assert_equal(a[:5], b[:5])
    assert not np.allclose(a[5], b[5])
    np.testing.assert_allclose(a[0, 0], [5., 50.])
    assert np.isnan(a[3]).all()


@pytest.mark.parametrize("days", [False, True])
def test_bootstrap_matches_explicit_draws(days):
    issue = np.arange(103) * L.S.HOUR
    count = (np.arange(103) % 4).astype(int)
    sums = (np.arange(103) * count)[:, None]
    rule = dict(seed=37, days=2, issues=8, min_days=3, min_issues=15, replicates=71)
    got = L.block_means(issue, count, sums, rule, days)
    if days:
        ids = issue // (24 * L.S.HOUR)
        c, v = np.bincount(ids, weights=count), np.bincount(ids, weights=sums[:, 0])
        block = 2
    else:
        c, v = count[count > 0], sums[count > 0, 0]
        block = 8
    rng = np.random.default_rng(37)
    expected = []
    for _ in range(71):
        starts = rng.integers(len(c), size=(len(c) + block - 1) // block)
        idx = ((starts[:, None] + np.arange(block)) % len(c)).ravel()[:len(c)]
        expected.append(v[idx].sum() / c[idx].sum())
    np.testing.assert_allclose(got[:, 0], expected)


def test_paired_support_and_unknown():
    y = np.array([[3., np.nan]])
    b = np.array([[[0., 4.], [np.nan, np.nan]]])
    scores = L.score(b, y, np.array([10.]), np.isfinite(y))
    assert np.isfinite(scores).all()
    with pytest.raises(ValueError):
        L.score(b, y, np.array([10.]), np.ones(y.shape, bool))
    spec = R.R.read(R.PROTOCOL)
    sums = np.zeros((1, 1, 2, 10, 5))
    got = L.report(np.array([0]), np.array([1]), sums, spec["arms"], ["x"], [6, 9],
                   spec["metrics"], spec["inference"])
    assert got["gate"] is None and got["curves"]["station"]["issues8"] is None


def test_frozen_digests_and_historical_anchors():
    spec = R.R.read(R.PROTOCOL)
    assert R.S.parent.text_sha(R.PROTOCOL.read_bytes()) == R.SHA
    assert spec["step2b_protocol"] == R.S.parent.text_sha(R.RB.PROTOCOL.read_bytes())
    for name in ("step2b", "step3", "step4"):
        for path in spec[name]:
            R.R4.checked(R.ROOT / "output/latency_voi_v1" / name / "formal", path, spec[name])


def test_independent_archive_audit(tmp_path):
    import runpy
    spec = R.R.read(R.PROTOCOL)
    rs = np.random.default_rng(3)
    issue = np.arange(45) * 24 * L.S.HOUR
    valid = rs.random((45, 4)) > .2
    counts = valid.sum(axis=1)
    sums = rs.random((45, 2, 2, 10, 5)) * counts[:, None, None, None, None]
    args = (spec["arms"], ["A", "B"], [6, 9], spec["metrics"])
    result = L.report(issue, counts, sums, *args, spec["inference"])
    root = tmp_path / "accept"
    farm = root / "sample"
    farm.mkdir(parents=True)
    R.packet(farm / "paired.npz", issue=issue, valid=valid, counts=counts, sums=sums, arms=spec["arms"])
    R.R.write(farm / "results.json", result)
    files = {"sample/" + f: R.R.file_sha(farm / f) for f in ("paired.npz", "results.json")}
    R.R.write(root / "completed.json", dict(status="COMPLETED", gate="NEGATIVE",
              farms=dict(sample=result["gate"]), files=files))
    audit = runpy.run_path(str(R.ROOT / "output/latency_voi_v1/step5/audit_results.py"))["audit"]
    assert audit(root)["verified_files"] == 2


def test_historical_reads_registered_year_receipts(monkeypatch):
    base = R.ROOT / "output/latency_voi_v1"
    spec = R.R.read(R.PROTOCOL)
    axes = R.R.read(R.RB.PROTOCOL)["axes"]
    # The workstation has archived requests and paired packets. Stop before heavy endpoint files.
    def reached_cells(axes, smoke):
        raise RuntimeError("verified historical requests")
    monkeypatch.setattr(R.B, "cells", reached_cells)
    with pytest.raises(RuntimeError, match="verified historical requests"):
        R.historical(base, "Kelmarsh_2022", spec, axes)


def test_historical_output_can_finish_and_resume(tmp_path):
    case = tmp_path / "Kelmarsh_2022"
    case.mkdir()
    receipt = case / "weights.json"
    R.R.write(receipt, {})
    digest = R.R.file_sha(receipt)
    R.checked_output(case, receipt.name, digest)
    R.R.write(tmp_path / "completed.json", dict(identity={}, status="COMPLETED",
              files={"Kelmarsh_2022/weights.json": digest}))
    assert R.verify_run(tmp_path, {})["status"] == "COMPLETED"
    with pytest.raises(ValueError):
        R.checked_output(case, "../Kelmarsh_2022/weights.json", digest)
