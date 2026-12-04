"""Step 2b regression tests use synthetic Step 1 and archived as-issued Step 2 intervals."""

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import latency_voi_step2b_lib as B
from scripts import run_latency_voi_step2b as R
from test_latency_voi_step2 import fixture_archive

S = B.S


def test_protocol_precedes_io():
    with pytest.raises(ValueError, match="CLI"):
        R.main(["--mode", "smoke", "--logs", "absent", "--protocol-sha256", "bad"])
    assert S.parent.lock_protocol(R.PROTOCOL, R.PROTOCOL_SHA256, R.PROTOCOL_SHA256)["stage"].endswith("2b")


def test_gate_equal_origins_and_bit_shrinkage():
    points = np.array([[0, 1], [0, 1], [0, 1]], float)
    truth = np.array([1, 1, 0])
    gate = B.fit_gate(points, truth, np.array([0, 0, 1]), np.array([1, 1, 0]), 1, 3)
    assert gate["parent"]["w"] == 0.5
    assert gate["child"][0]["w"] == 0.375 and gate["child"][1]["w"] == 0.625
    assert gate["child"][1]["origins"] == 1
    np.testing.assert_allclose(B.center(points, np.array([1, 1, 0]), gate, "full"), [0.625, 0.625, 0.375])
    same = B.fit_gate(points * 0, truth, np.arange(3), np.ones(3), 1, 30)
    assert all(c["w"] == 0.5 for c in same["child"])


def test_b2_cutoff_and_shrunk_quantiles():
    t = np.arange(60)
    unit = np.zeros(60, int)
    unit[-1] = 2
    power = np.column_stack([t, t + 0.5])
    truth = t + 10.0
    bit = np.zeros(60, bool)

    def fit(y):
        return B.fit(power, y, t, unit, t + 2, bit, 50, 1.0, B.Params())

    model = fit(truth)
    truth[49:] += 1000
    assert model == fit(truth)
    assert model["rows"] == 49 and model["cutoff"] == 50
    for arm in B.ARMS:
        q = B.curves(model, arm, power, unit, bit, 1)
        assert np.isfinite(q).all() and np.all(np.diff(q) >= 0)
        assert q[-1, 0] > 1  # No physical hard clipping; rare turbine uses the farm bank.
        assert np.array_equal(q, B.curves(model, arm, power, unit, ~bit, 1))
    base = np.zeros(13)
    table, n = B.shrink(base, np.array([1.0, 3.0]), np.array([1, 1]), 3)
    np.testing.assert_allclose(table, np.quantile([1.0, 3.0], S.LEVELS) / 4)
    assert n == 1 and B.bank(t[:19], truth[:19], t[:19], bit[:19], 30) is None


def test_aci_feedback_only_after_maturity():
    from types import SimpleNamespace

    g = SimpleNamespace(schedule=np.arange(10), y=np.full((10, 1), 25.0), due=(np.arange(10) + 3)[:, None])
    values = np.tile(np.arange(51.0), (10, 4, 1))
    before, n = B.issue(g, 0, values)
    assert n == 7
    g.y[4:] = 100
    after, _ = B.issue(g, 0, values)
    np.testing.assert_array_equal(before[:7], after[:7])
    assert not np.array_equal(before[7:, :, 1], after[7:, :, 1])
    np.testing.assert_equal(before[:, :, 0], after[:, :, 0])


def test_g1_is_pool_of_scores():
    bounds = np.zeros((1, 1, 4, 2, 2))
    g = type("Field", (), dict(y=np.ones((1, 1)), count=np.ones(1), unit_kw=1))
    lg = np.array([[[0.0, 0.0]]])
    lug = lg + 2
    metrics, _ = R.metrics_for({"bounds": bounds}, [lg, lug], g)
    assert metrics[0, 0, 1, 0] == 20 and metrics[0, 0, 1, 1] == 0
    assert B.metric((lg + lug) / 2, g.y, np.ones((1, 1)))[0, 0, 0] == 0


def test_selection_limits_and_hygiene():
    seen = []

    def evaluate(p):
        score = 1 + (p.shrinkage_m == 30) * 0.01 + (p.gate_lambda == 30) * 0.001
        return dict(**{"is": [score, 0.5, 0.5]}, error=[0.01, 0.01, 0.01], fraction=1.0)

    p, metrics = B.choose(evaluate, lambda _, knob, *rest: seen.append(knob))
    assert seen == ["shrinkage_m", "gate_lambda"] and p == B.Params(60, 60) and len(metrics) == 5
    assert B.choose(lambda _: None, lambda *_: pytest.fail())[0] == B.Params()
    assert B.hygiene(0.015, 0.001) and not B.hygiene(0.015001, 0.001)


def test_paired_bootstrap_and_gate():
    length = 42
    t = np.arange(length) * 24 * S.HOUR
    scores = np.ones((length, 4, 2, 7, 5))
    scores[:, :, :, 0, 0] = 0.5
    scores[..., 1] = 0.9
    valid = np.ones((length, 4), bool)
    bs = dict(
        primary_days=7,
        min_populated_days=35,
        sensitivity_issues=8,
        min_distinct_issues=40,
        seed=2024,
        replicates=2000,
        ci=[0.025, 0.975],
    )
    r, flag = B.inference(t, scores, valid, bs)
    assert flag and r["pool"]["days7"]["valid_draws"] == 2000
    np.testing.assert_allclose(np.asarray(r["LG"]["issues8"]["bounds"])[..., 0], 0.5)
    scores[:, :, 1, 0, 1] = 0.7
    assert B.inference(t, scores, valid, bs)[1] is False
    assert B.inference(t, scores, valid & False, bs)[1] is None


def make_inputs(logs):
    one, parent = fixture_archive(logs)
    spec = copy.deepcopy(json.loads(R.PROTOCOL.read_bytes()))
    axes = spec["axes"]
    axes.update(parent["axes"])
    axes.update(farms=["Kelmarsh"], infos=["LG", "LUG"])
    farm = "Kelmarsh"
    reg = R.R.read(one / "registry.json")
    for bb in axes["backbones"]:
        src = S.pack_name(farm, (bb, 2024, "LG", 6))
        dst = S.pack_name(farm, (bb, 2024, "LUG", 6))
        with np.load(one / src) as z:
            values = {k: z[k] for k in z.files}
        for s in S.SEGMENTS:
            truth = values[s + "_point"] + values[s + "_residual"]
            values[s + "_point"] += np.float32(0.25)
            values[s + "_residual"] = truth - values[s + "_point"]
        R.R.save_arrays(one / dst, **values)
        reg[dst] = {**reg[src], "sha256": R.R.file_sha(one / dst), "bytes": (one / dst).stat().st_size}
        reg.pop("other/" + str(axes["backbones"].index(bb)))
    R.R.write(one / "registry.json", reg)
    done = R.R.read(one / "completed.json")
    done["registry_sha256"] = R.R.file_sha(one / "registry.json")
    R.R.write(one / "completed.json", done)
    step1 = spec["inputs"]["step1"]
    step1["formal_raw_sha256"] = {n: R.R.file_sha(one / n) for n in step1["formal_raw_sha256"]}
    two = one.parents[1] / "step2/formal"
    allow = {n: e["sha256"] for n, e in reg.items() if n.startswith("marginals/")}
    registry = {}
    for phase in ("select", "accept"):
        geo = B.Geometry(one, farm, spec, phase, allow)
        g = geo.field
        request = f"issued_intervals/{g.split}/{farm}/requests.npz"
        issued = np.isfinite(g.y)
        R.R.save_arrays(
            two / request,
            issue=g.schedule,
            truth=g.y,
            roster=g.roster,
            issued=issued,
            units=g.units,
            available=g.due,
            capacity=g.unit_kw * g.count,
        )
        registry[request] = R.R.file_sha(two / request)
        for cell in B.cells(axes, False):
            for info in axes["infos"]:
                name = R.control_name(g.split, farm, cell, info)
                box = np.full((*g.y.shape, 3, 2, 2), np.nan)
                box[:, :, 0, 1, 0] = np.where(issued, 130.0, np.nan)
                box[:, :, 0, 1, 1] = np.where(issued, 180.0, np.nan)
                R.R.save_arrays(two / name, bounds=box)
                registry[name] = R.R.file_sha(two / name)
        if phase == "select":
            R.R.write(two / "v1_registry.json", registry)
    R.R.write(two / "registry.json", registry)
    two_spec = spec["inputs"]["step2"]
    code = dict(commit=two_spec["run_commit"], protocol_sha256=two_spec["protocol_sha256_lf"])
    R.R.write(
        two / "completed.json",
        dict(
            status="COMPLETED",
            mode="formal",
            identity=dict(code=code),
            registry_sha256=R.R.file_sha(two / "registry.json"),
        ),
    )
    R.R.write(two / "freeze.json", dict(parameters=dict(power_bins=3, shrinkage_k=80, memory_W=128)))
    two_spec["formal_raw_sha256"] = {n: R.R.file_sha(two / n) for n in two_spec["formal_raw_sha256"]}
    return spec


def test_synthetic_three_phases_and_freeze(tmp_path_factory, monkeypatch):
    logs = tmp_path_factory.mktemp("step2b")
    spec = make_inputs(logs)
    protocol = logs / "fixture.json"
    R.R.write(protocol, spec)
    sha = R.R.file_sha(protocol)
    monkeypatch.setattr(R, "PROTOCOL", protocol)
    monkeypatch.setattr(R, "PROTOCOL_SHA256", sha)
    monkeypatch.setattr(R, "identity", lambda: ({"commit": "fixture", "protocol_sha256": sha}, False))
    args = ["--logs", str(logs), "--protocol-sha256", sha, "--threads", "2", "--mode"]
    reads = []
    reader = S.Members.read

    def observe(obj, name):
        reads.append(name)
        return reader(obj, name)

    monkeypatch.setattr(S.Members, "read", observe)
    R.main(args + ["smoke"])
    R.main(args + ["formal", "--phase", "select"])
    assert not any(s.startswith("V2_") for s in reads)
    out = logs / "latency_voi_v1/step2b/formal"
    freeze = out / "freeze.json"
    raw = freeze.read_bytes()
    freeze.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="freeze"):
        R.main(args + ["formal", "--phase", "accept"])
    assert not any(s.startswith("V2_") for s in reads)
    freeze.write_bytes(raw)
    R.main(args + ["formal", "--phase", "accept"])
    assert "V2_point" in reads
    done = R.R.read(out / "completed.json")
    assert done["status"] == "COMPLETED" and R.R.file_sha(out / "registry.json") == done["registry_sha256"]
    for n, file_hash in R.R.read(out / "registry.json").items():
        assert R.R.file_sha(out / n) == file_hash
    assert len(R.R.read(out / "fit_audit.json")["files"]) == 2
    with pytest.raises(FileExistsError):
        R.main(args + ["formal", "--phase", "accept"])
