"""Synthetic-only Step 2 archive tests, including the three real runner entry points."""
import ast
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import latency_voi_step2_lib as L
from scripts import run_latency_voi_step2 as R

SPEC = json.loads(R.PROTOCOL.read_bytes())


@pytest.fixture
def logs(tmp_path_factory):
    return tmp_path_factory.mktemp("replay")


def fixture_archive(logs):
    spec = copy.deepcopy(SPEC)
    axes = spec["axes"]
    axes.update(utc_edges={"Kelmarsh": ["2020-02-01", "2020-02-03", "2020-02-05"]},
                seeds=[2024], infos=["LG"], delays_h=[6])
    root = logs / "latency_voi_v1/step1/formal"
    root.mkdir(parents=True)
    registry = {}

    def store(name, arrays):
        path = root / name
        R.save_arrays(path, **arrays)
        registry[name] = dict(bytes=path.stat().st_size, sha256=R.file_sha(path),
                              members={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in arrays.items()})

    start = L.ns("2020-02-01")
    keys = dict(units=np.array([1, 2, 3], dtype="int16"), quantile_levels=L.LEVELS)
    margins = {}
    for s, offset in zip(L.SEGMENTS, [-144, -96, -48, 0, 48]):
        periods = np.arange(45, dtype=np.int64)
        issue = start + L.HOUR * (np.tile(periods, 3) + offset)
        turbine = np.repeat(keys["units"], len(periods))
        end = issue[:, None] + np.arange(1, 5) * L.HOUR
        truth = (50 + 12 * np.sin((end - start) / L.HOUR + turbine[:, None])).astype("float32")
        point = (truth + np.cos(turbine[:, None] + (end - start) / L.HOUR) * 2).astype("float32")
        q = point[:, :, None] + (L.LEVELS - .5) * 10
        bit = ((end - start) // L.HOUR) % 2 == 1
        data = dict(turbine=turbine, issue=issue, target_end=end, available=end + L.HOUR, truth=truth,
                    eval_mask=np.isfinite(truth), m_d6=bit, scoring_issue=np.unique(issue),
                    scoring_units=np.ones((len(periods), 3), bool))
        arrays = dict(point=point, residual=truth - point, quantiles=q, source=np.zeros(end.shape, np.int8))
        if s == "B1":
            q[:] = np.nan
            arrays["source"][:] = 2
        keys.update({f"{s}_{k}": v for k, v in data.items()})
        margins.update({f"{s}_{k}": v for k, v in arrays.items()})
    store("marginals/Kelmarsh/keys.npz", keys)
    for cell in L.cell_axes(spec):
        store(L.pack_name("Kelmarsh", cell), margins)
    for n in range(3474 - len(registry)):
        registry[f"other/{n}"] = {}
    R.write(root / "registry.json", registry)
    R.write(root / "results.json", dict(step2_gate=dict(enter_step2=True)))
    R.write(root / "completed.json", dict(code=dict(protocol_sha256=spec["input"]["step1_protocol_sha256_lf"]),
                                          status="COMPLETED", mode="formal", gate=True, entries=3474,
                                          registry_sha256=R.file_sha(root / "registry.json"),
                                          results_sha256=R.file_sha(root / "results.json")))
    spec["input"]["sha256_raw"] = {n: R.file_sha(root / n) for n in spec["input"]["sha256_raw"]}
    return root, spec


def test_protocol_and_ast():
    assert L.parent.lock_protocol(R.PROTOCOL, R.PROTOCOL_SHA256, R.PROTOCOL_SHA256) == SPEC
    with pytest.raises(ValueError, match="CLI"):
        R.main(["--mode", "smoke", "--logs", "missing", "--protocol-sha256", "bad"])
    banned = {"glob", "rglob", "listdir", "walk", "scandir", "iterdir", "run_x1", "run_x2", "run_x5"}
    for path in (L.__file__, R.__file__):
        for node in ast.walk(ast.parse(Path(path).read_text("utf-8"))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [n.name for n in node.names] + [getattr(node, "module", None) or ""]
                assert not any(set(n.split(".")) & banned for n in names)
            if isinstance(node, ast.Attribute):
                assert node.attr not in banned


@pytest.mark.parametrize("name", ["../keys.npz", "marginals/*", "HoT_2025/q", "Kelmarsh_2022",
                                  "Penmanshiel_2021", "holdout/data", "a\\b", "/keys"])
def test_exact_path(logs, name):
    with pytest.raises(ValueError):
        L.exact_path(logs, name, {name})


def test_nonallowlisted(logs):
    with pytest.raises(ValueError):
        L.exact_path(logs, "foreign.npz", {"keys.npz"})


@pytest.mark.parametrize("phase", ["smoke", "select"])
def test_member_gate_and_parent_hash(logs, phase):
    root, spec = fixture_archive(logs)
    allowed = L.admit(root, spec)
    name = "marginals/Kelmarsh/keys.npz"
    with L.Members(L.exact_path(root, name, allowed), phase) as r:
        with pytest.raises(PermissionError):
            r.read("V2_truth")
        assert r.read("B2_truth").shape[1] == 4
    p = root / "results.json"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="Raw SHA"):
        L.admit(root, spec)


def test_feedback_order_and_once():
    f = L.Feedback()
    box = np.tile([0., 1.], (3, 1))
    f.alpha[:] = .02
    f.enqueue(101, 1, box, 0)
    f.enqueue(100, 2, box, 1)
    f.enqueue(101, 3, box, 2)
    f.mature(99, [0., 5., np.nan])
    assert f.consumed == 0
    f.mature(101, [0., 5., np.nan])
    assert f.consumed == 2
    np.testing.assert_allclose(f.alpha, .021)
    f.mature(105, [])
    assert f.consumed == 2


def test_schaake_and_pit():
    bins = np.array([0, 0, 1])
    bits = np.array([1, 0, 0])
    base, shrunk, n, _ = L.weights(bins, bits, 0, 1, 2)
    np.testing.assert_allclose(shrunk, [2/3, 1/3, 0])
    assert n == 1
    base, shrink, n, _ = L.weights(bins, bits, 1, 1, 20)
    np.testing.assert_array_equal(base, shrink)
    assert n == 0
    assert L.weights(bins, bits, 9, 1, 20)[3]
    curves = np.tile(np.arange(13.), (4, 1))
    curves[:, 4:7] = 4
    ans = L.pit(curves, np.array([-2., 15., 4., 2.5]))
    np.testing.assert_allclose(ans, [0, 1, (L.LEVELS[4] + L.LEVELS[6])/2,
                                     (L.LEVELS[2] + L.LEVELS[3])/2])
    ranks = L.scenario_ranks(np.ones((2, 2)), np.array([10, 20]), np.array([.5, .5]))
    np.testing.assert_array_equal(ranks[:, 0], np.arange(51))
    sc = L.scenario_sums(curves[None, :2], ranks)
    assert np.all(np.diff(sc) >= 0) and np.isfinite(sc).all()
    low, high = L.interval(sc[0], .1)
    assert low < high


def test_roster_archive_gap_and_future_outcomes(logs):
    root, spec = fixture_archive(logs)
    allowed = L.admit(root, spec)
    geom = L.Farm(root, spec, "Kelmarsh", "select", allowed)
    cells = L.cell_axes(spec)
    train, cur, finite = L.load_cell(root, allowed, geom, cells[0], True)
    good, supported = geom.domain(finite, np.isfinite(cur[..., 0]))
    common = good & supported
    first = np.flatnonzero(common[:, 0])[0]
    roster = geom.roster.copy()
    old = L.replay(geom, cells[0], L.Parameters(), train, cur, finite, common)
    cut = first + 10
    future = geom.due > geom.schedule[cut]
    altered = geom.y[future][::-1].copy()
    altered[::2] = np.nan
    geom.y[future] = altered
    new = L.replay(geom, cells[0], L.Parameters(), train, cur, finite, common)
    np.testing.assert_equal(old["bounds"][:cut + 1], new["bounds"][:cut + 1])
    np.testing.assert_equal(geom.roster, roster)
    assert np.isfinite(old["bounds"][common]).all()
    mask = np.isfinite(cur[..., 0])
    mask[geom.rows[first, 0], 0] = False
    gap, _ = geom.domain(finite, mask)
    assert not gap[first, 0] and geom.count[first] == 3


def make_objective(score, sparse=0., fraction=1.):
    return {"is": [0., score, 0.], "error": [.1, .1, .1], "fraction": fraction, "sparse": sparse}


@pytest.mark.parametrize("sparse,knob", [(.26, "power_bins"), (.25, "memory_W")])
def test_select_two_rounds_and_ties(sparse, knob):
    log = []
    def evaluate(p):
        return make_objective(1 if p == L.Parameters() else .95, sparse)
    selected, metrics = L.select(evaluate, lambda n, p, m, grid: log.append(grid))
    assert len(log) == 2 and len(metrics) == 5
    assert len({getattr(p, knob) for p in log[1]}) == 3
    assert selected == L.Parameters(shrinkage_k=80)
    p, other = L.Parameters(), L.Parameters(power_bins=2)
    for score, fraction in [(1 - 1e-9, 1.), (.9, .95)]:
        assert L.choose(p, {p: make_objective(1), other: make_objective(score, fraction=fraction)}) == p
    assert L.select(lambda _: None, lambda *_: pytest.fail())[0] == p


def test_bootstrap_and_gate():
    n = 43
    time = np.arange(n) * 24 * L.HOUR
    valid = np.ones((n, 4), bool)
    valid[3] = False
    rows = np.ones((n, 4, 2, 3, 2))
    rows[:, :, :, 1, 0] = .5
    for kind in (True, False):
        ci = L.paired_bootstrap(time, rows, valid, SPEC["evaluation"]["bootstrap"], kind)
        assert ci["valid_draws"] == 2000
        np.testing.assert_allclose(np.asarray(ci["bounds"])[..., 0], .5)
        assert L.farm_gate(ci, np.zeros((2, 3)))
    assert L.overall_gate(dict(a=True, b=None, c=False)) == "INSUFFICIENT"
    assert L.overall_gate(dict(a=True, b=True, c=None)) == "PASS"
    assert L.overall_gate(dict(a=False, b=False, c=None)) == "NEGATIVE"


def test_real_axes_and_simultaneous_cell_support(logs):
    cells = L.cell_axes(SPEC)
    assert len(cells) == 60 and all(sum(c[0] == b for c in cells) == 30 for b in SPEC["axes"]["backbones"])
    root, spec = fixture_archive(logs)
    allowed = L.admit(root, spec)
    g = L.Farm(root, spec, "Kelmarsh", "select", allowed)
    reduced = L.cell_axes(spec)
    _, cur, finite = L.load_cell(root, allowed, g, reduced[0])
    complete, supported = g.domain(finite, np.isfinite(cur[..., 0]))
    i = np.flatnonzero((complete & supported)[:, 0])[0]
    name = L.pack_name("Kelmarsh", reduced[1])
    with np.load(root / name, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    row = np.flatnonzero(g.slices["V1"])[g.rows[i, 1]]
    arrays["V1_source"][row, 0], arrays["V1_quantiles"][row, 0] = 2, np.nan
    R.save_arrays(root / name, **arrays)
    good, enough = L.shared_domain(root, allowed, g, reduced)
    assert not good[i, 0] and enough[i, 0]
    assert np.all(good[i, 1:])


def test_output_follows_independent_order_statistics():
    cur = np.stack([L.LEVELS * 10, L.LEVELS * 100])[None, :, :]
    ranks = np.stack((np.arange(51), np.arange(50, -1, -1)), axis=1)
    expected = [np.interp(L.GRID[i], L.LEVELS, cur[0, 0]) +
                np.interp(L.GRID[50-i], L.LEVELS, cur[0, 1]) for i in range(51)]
    np.testing.assert_allclose(L.scenario_sums(cur, ranks)[0], np.sort(expected))
    np.testing.assert_allclose(L.interval(np.sort(expected), .12), np.quantile(expected, [.06, .94]))


def test_parallel_cell_checkpoints(logs):
    root, spec = fixture_archive(logs)
    allowed = L.admit(root, spec)
    g = L.Farm(root, spec, "Kelmarsh", "smoke", allowed)
    cells = L.cell_axes(spec, smoke=True)
    ok, enough = L.shared_domain(root, allowed, g, cells)
    folder = logs / "packets"
    context = (root, allowed, g, L.Parameters(), ok & enough, folder, "synthetic_run")
    names = R.run_cells(context, cells, 2)
    assert len(names) == 2
    assert R.run_cells(context, cells, 1) == names
    path = folder / names[0]
    path.write_bytes(path.read_bytes() + b"alter")
    with pytest.raises(ValueError, match="Checkpoint"):
        R.run_cells(context, cells, 1)


def test_redirected_archive(logs):
    target = logs / "archive"
    target.mkdir()
    (target / "keys.npz").touch()
    link = logs / "redirect"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            raise
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    with pytest.raises(ValueError, match="edirect"):
        L.exact_path(logs, "redirect/keys.npz", {"redirect/keys.npz"})


def test_future_mask_cannot_change_issuance(logs):
    root, spec = fixture_archive(logs)
    allowed = L.admit(root, spec)
    cell = L.cell_axes(spec)[0]
    def run():
        g = L.Farm(root, spec, "Kelmarsh", "select", allowed)
        train, current, finite = L.load_cell(root, allowed, g, cell)
        good, enough = g.domain(finite, np.isfinite(current[..., 0]))
        result = L.replay(g, cell, L.Parameters(), train, current, finite, good & enough)
        return g.roster, result["bounds"], g.schedule
    roster, before, schedule = run()
    path = root / "marginals/Kelmarsh/keys.npz"
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    cut = 18
    later = arrays["V1_available"] > schedule[cut]
    arrays["V1_truth"][later] = np.nan
    arrays["V1_eval_mask"][later] = False
    arrays["V1_scoring_units"][:] = False
    R.save_arrays(path, **arrays)
    after_roster, after, _ = run()
    np.testing.assert_array_equal(roster, after_roster)
    np.testing.assert_equal(before[:cut+1], after[:cut+1])




def test_end_to_end_and_freeze_tamper(logs, monkeypatch):
    _, spec = fixture_archive(logs)
    protocol = logs / "synthetic.json"
    R.write(protocol, spec)
    pin = R.file_sha(protocol)
    monkeypatch.setattr(R, "PROTOCOL", protocol)
    monkeypatch.setattr(R, "PROTOCOL_SHA256", pin)
    monkeypatch.setattr(R, "code_identity", lambda: (dict(commit="fixture", protocol_sha256=pin), False))
    common = ["--logs", str(logs), "--protocol-sha256", pin]
    touched = []
    original = L.Members.read
    def read_member(self, name):
        touched.append(name)
        return original(self, name)
    monkeypatch.setattr(L.Members, "read", read_member)
    R.main(common + ["--mode", "smoke"])
    R.main(common + ["--mode", "formal", "--phase", "select"])
    assert not any(n.startswith("V2_") for n in touched)
    out = logs / "latency_voi_v1/step2/formal"
    assert not (out / "completed.json").exists()
    path = out / "freeze.json"
    original_freeze = path.read_bytes()
    path.write_bytes(original_freeze + b" ")
    with pytest.raises(ValueError, match="freeze"):
        R.main(common + ["--mode", "formal", "--phase", "accept"])
    assert not any(n.startswith("V2_") for n in touched)
    path.write_bytes(original_freeze)
    R.main(common + ["--mode", "formal", "--phase", "accept"])
    assert "V2_truth" in touched
    done = R.read(out / "completed.json")
    assert done["status"] == "COMPLETED" and done["gate"] == "NEGATIVE"
    assert R.read(out / "results.json")["farms"]["Kelmarsh"]["pass"] is None
    assert done["registry_sha256"] == R.file_sha(out / "registry.json")
    for name, checksum in R.read(out / "registry.json").items():
        assert checksum == R.file_sha(out / name)
    with pytest.raises(FileExistsError):
        R.main(common + ["--mode", "formal", "--phase", "accept"])
