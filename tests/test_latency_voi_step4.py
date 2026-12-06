"""Causality, paired contrasts, input isolation and real Step 4 CLI transitions."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_latency_voi_step4 as runner

L, S, R = runner.L, runner.S, runner.R
SPEC = json.loads(runner.PROTOCOL.read_bytes())
RULE = SPEC["method"]


def example(n=96):
    issue = np.arange(n) * S.HOUR
    truth = np.sin(np.arange(n) * .7)
    lg = np.tile([3., 5.], (n, 1))
    lug = np.tile([-1., 1.], (n, 1))
    sources = np.stack([(lg + lug) / 2, lg, lug], axis=1)
    return issue, issue + 3 * S.HOUR, truth, np.full(n, 10.), sources


def test_delayed_feedback_and_independent_baseline():
    t, due, y, cap, src = example()
    src[:28, 1] = np.nan
    y[31] = np.nan
    box, _, weights, matured = L.replay(t, due, y, cap, src, 168, RULE)
    assert np.isnan(box[:28, 0]).all()
    assert box[25, 1, 1] == pytest.approx(np.sort(np.abs(y[:23]))[21])
    assert matured[55] == 24 and weights[-1, 0] == 1
    y2 = y.copy()
    y2[40:] = 1e5
    other = L.replay(t, due, y2, cap, src, 168, RULE)
    np.testing.assert_equal(other[0][:43], box[:43])
    assert not np.array_equal(other[0][-1], box[-1])
    assert np.all(box[np.isfinite(box[..., 0]), 0] <= box[np.isfinite(box[..., 1]), 1])


def test_window_eviction_ties_and_regime_loss():
    weights = np.arange(11) / 10
    hist = L.LossHistory(100, weights)
    assert hist.indices(-1, RULE) == (5, 5)
    for _ in range(80):
        hist.add(0, weights.copy())
    for _ in range(20):
        hist.add(1, 1 - weights)
    assert hist.indices(1, RULE) == (10, 0)
    for _ in range(100):
        hist.add(-1, np.zeros(11))
    assert hist.indices(1, RULE) == (5, 5)


def test_conformal_rank_eviction_and_disagreement_at_issue():
    window = L.OrderedWindow(20)
    for i in range(21):
        window.add(20 - i)
    assert window.median() == 9.5 and window.conformal90() == 18
    t, due, y, cap, src = example(32)
    src[25, 1] += 9
    out, reg, _, _ = L.replay(t, due, y, cap, src, 168, RULE)
    assert np.all(reg[:20] == -1) and reg[24:27].tolist() == [0, 1, 0]
    assert np.all(out[:, 6] == src[:, 1:].mean(axis=1))


def test_coverage_blocks_selection_and_acceptance():
    def report(score, hit):
        return {"farm": {"means": [[[score, hit]]]}}
    assert L.select_window([168, 504], {168: report(.4, .90), 504: report(.3, .88)}) == 168
    assert L.select_window([168, 504], {168: report(.4, .91), 504: report(.3, .90)}) == 504
    ev = copy.deepcopy(SPEC["evaluation"])
    ev["bootstrap"].update(replicates=80)
    ev["minimum_draws"] = 78
    issue = np.arange(24 * 40) * S.HOUR
    means = np.ones((len(issue), 1, 2, 7, 2))
    means[..., 0, 0] = .8
    means[..., 1] = .90
    valid = np.ones((len(issue), 1), bool)
    assert L.inference(issue, means, valid, ev)[1] is True
    means[:, :, 1, 3, 0] = .8
    assert L.inference(issue, means, valid, ev)[1] is False
    assert L.inference(issue, means, valid & False, ev)[1] is None


def fake_split(root, split, spec):
    farm = "Kelmarsh"
    prefix = f"issued_intervals/{split}/{spec['parent']['tag']}/{farm}"
    n = 80
    t, _, y, _, src = example(n)
    if split == "V2":
        t += 80 * S.HOUR
    cap = np.full(n, 4100)
    truth = np.repeat(y[:, None], 4, axis=1)
    due = t[:, None] + S.HOUR * np.arange(2, 6)
    valid = np.ones((n, 4), bool)
    req = f"issued_intervals/{split}/{farm}/requests.npz"
    R.save_arrays(root / req, issue=t, capacity=cap, available=due, truth=truth, step2_issued=valid,
                  roster=np.ones((n, 2), bool), units=[1, 2])
    files = [req]
    sums = np.zeros((n, 4, 2, 7, 5))
    bounds = np.broadcast_to(src[:, None, :, None, :], (n, 4, 3, 2, 2))
    bounds = np.concatenate([bounds, bounds[:, :, :1]], axis=2)
    for b, bb in enumerate(spec["axes"]["backbones"]):
        name = f"{prefix}/{bb}_2024_d6.npz"
        R.save_arrays(root / name, bounds=bounds)
        files.append(name)
        for arm, j in enumerate([0, 2, 3]):
            lo, hi = src[:, arm].T
            width = hi - lo
            loss = width + 20 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
            sums[:, :, b, j] = np.stack((loss/cap, (lo <= y) & (y <= hi), width/cap, loss, width), axis=1)[:, None]
    paired = f"{prefix}/paired.npz"
    R.save_arrays(root / paired, issue=t, count=valid.astype(int), sums=sums, backbones=spec["axes"]["backbones"],
                  arms=runner.B.COMPARATORS, metrics=runner.B.METRICS)
    return {k: R.file_sha(root / k) for k in files + [paired]}


def test_cli_phases_windows_freeze_and_archived_keys(tmp_path_factory, monkeypatch):
    logs = tmp_path_factory.mktemp("step4")
    parent = logs / "latency_voi_v1/step2b/formal"
    formal = parent.parents[1] / "step4/formal"
    spec = copy.deepcopy(SPEC)
    spec["axes"].update(farms=["Kelmarsh"], seeds=[2024], delays_h=[6])
    v1 = fake_split(parent, "V1", spec)
    v2 = fake_split(parent, "V2", spec)
    R.write(parent / "v1_registry.json", v1)
    R.write(parent / "registry.json", {**v1, **v2})
    for index in ("v1_registry.json", "registry.json"):
        spec["parent"][index] = R.file_sha(parent / index)
    protocol = logs / "protocol.json"
    R.write(protocol, spec)
    sha = R.file_sha(protocol)
    monkeypatch.setattr(runner, "PROTOCOL", protocol)
    monkeypatch.setattr(runner, "PROTOCOL_SHA256", sha)
    monkeypatch.setattr(runner, "identity", lambda: ({"test": 1}, False))
    calls = []
    original = runner.checked

    def traced(root, name, registry):
        calls.append((root, name))
        return original(root, name, registry)
    monkeypatch.setattr(runner, "checked", traced)
    args = ["--logs", str(logs), "--protocol-sha256", sha, "--workers", "1", "--mode"]
    runner.main(args + ["smoke"])
    runner.main(args + ["formal", "--phase", "select"])
    freeze = formal / "freeze.json"
    frozen = freeze.read_bytes()
    freeze.write_bytes(frozen + b" ")
    with pytest.raises(ValueError, match="freeze"):
        runner.main(args + ["formal", "--phase", "accept"])
    assert all("/V2/" not in name and (root != parent or name != "registry.json") for root, name in calls)
    freeze.write_bytes(frozen)
    runner.main(args + ["formal", "--phase", "accept"])
    assert any("/V2/" in name for _, name in calls)
    assert R.read(formal / "completed.json")["gate"] == "INSUFFICIENT" or (
        R.read(formal / "completed.json")["gate"] == "NEGATIVE")
    for n, digest in R.read(formal / "registry.json").items():
        assert R.file_sha(formal / n) == digest
    with pytest.raises(FileExistsError):
        runner.main(args + ["formal", "--phase", "accept"])


def test_real_protocol_locked_before_io():
    assert S.parent.lock_protocol(runner.PROTOCOL, runner.PROTOCOL_SHA256, runner.PROTOCOL_SHA256) == SPEC
    with pytest.raises(ValueError, match="CLI"):
        runner.main(["--logs", "missing", "--mode", "smoke", "--protocol-sha256", "bad"])
