"""Score frozen as-issued decisions and replay two pre-calibration farm blends."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import latency_voi_step2_lib as S
from scripts import latency_voi_step2b_lib as B
from scripts import latency_voi_step5_lib as L
from scripts import run_latency_voi_step2 as R
from scripts import run_latency_voi_step2b as RB
from scripts import run_latency_voi_step4 as R4

PROTOCOL = ROOT / "configs/latency_voi_step5_protocol.json"
SHA = "3440f7a5befbd8cad6c6b994bfdcc86617e58f047d4dc535d59fb7304f1a684b"


def packet(path, **arrays):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def load_bounds(root, name, registry):
    with np.load(R4.checked(root, name, registry), allow_pickle=False) as z:
        return z["bounds"]


def deposited_scores(original, old, truth, cap, valid):
    scores = [L.score(original[:, :, i], truth, cap, valid) for i in range(3)]
    first, second = [L.score(x, truth, cap, valid) for x in old]
    return scores + [first, second, (first + second) / 2]


def reference(path, issue, axes):
    valid, expected = R4.parent_packet(path, issue, 15, axes)
    # Parent order full/LUG/LG; convert to Step 5 full/LG/LUG and (IS, hit, width).
    return valid, expected[:, :, :, [0, 2, 1], :3].sum(axis=1)


def verify_parent(sums, expected, seeds):
    actual = sums[:, :, :, :3, 2:].sum(axis=2) * seeds
    S.require(np.allclose(actual, expected, rtol=1e-11, atol=1e-8), "Parent per-issue scores differ")


def development(base, out, phase, farm, spec, parent, admitted, locked):
    mode = "accept" if phase == "accept" else "select"
    split = "V2" if mode == "accept" else "V1"
    axes = parent["axes"]
    src, allowed, old, paths = admitted
    geo = B.Geometry(src, farm, parent, mode, allowed)
    g = geo.field
    cells = B.cells(axes, False)
    if phase == "smoke":
        cells = [c for c in cells if c[1] == axes["seeds"][0] and c[2] == 6]
    controls = RB.Controls(old, paths, mode, dict(axes, farms=[farm]), cells)
    issued = controls.requests(g)
    cap = g.count * g.unit_kw
    root = base / "step2b/formal"
    post_root = base / "step4/formal"
    index = "registry.json" if mode == "accept" else "v1_registry.json"
    src_index = R.read(R4.checked(root, index, spec["step2b"]))
    v1_index = R.read(R4.checked(root, "v1_registry.json", spec["step2b"]))
    post_index = R.read(R4.checked(post_root, index, spec["step4"]))
    prefix = f"issued_intervals/{split}/m30-l30/{farm}"
    valid, expected = reference(R4.checked(root, prefix + "/paired.npz", src_index), g.schedule, axes)
    S.require((~valid | (issued & np.isfinite(g.y))).all(), "Invalid parent mask")
    delays = sorted({c[2] for c in cells})
    sizes = (len(g.schedule), len(axes["backbones"]), len(delays), len(spec["arms"]), len(spec["metrics"]))
    sums = np.zeros(sizes)
    weights, issued_files = {}, {}
    seeds = len({c[1] for c in cells})
    for cell in cells:
        bb, seed, delay = cell
        key = f"{bb}_{seed}_d{delay}"
        fit_name = f"issued_intervals/V1/m30-l30/{farm}/{key}.fit.json"
        fit = R.read(R4.checked(root, fit_name, v1_index))
        pts = B.pair_points(src, allowed, geo, mode, cell)
        weights[key] = (locked[key] if mode == "accept" else
                        L.static_weight(geo.segment, pts, g.cutoff, g.unit_kw))
        src_bounds = load_bounds(root, f"{prefix}/{key}.npz", src_index)[:, :, :, 1]
        pre = L.blend_cell(geo, pts, delay, fit, src_bounds, weights[key]["weight_LUG"])
        path = out / "issued" / (key + ".npz")
        path.parent.mkdir(exist_ok=True)
        packet(path, bounds=pre, arms=["pre_static", "pre_equal"], issue=g.schedule)
        issued_files[path.name] = R.file_sha(path)
        post = load_bounds(post_root, f"issued_intervals/{split}/w168/{farm}/{key}.npz", post_index)
        S.require(np.array_equal(post[:, :, [2, 4, 3]], src_bounds[:, :, :3], equal_nan=True),
                  "Step 4 sources differ")
        old_pair = [controls.read(farm, cell, info, issued) for info in ("LG", "LUG")]
        values = deposited_scores(src_bounds, old_pair, g.y, cap, valid)
        values += [L.score(x, g.y, cap, valid) for x in (pre[:, :, 0], pre[:, :, 1], post[:, :, 6], post[:, :, 1])]
        sums[:, axes["backbones"].index(bb), delays.index(delay)] += np.stack(values, axis=1) / seeds
    if phase != "smoke":
        verify_parent(sums, expected, seeds)
    R.write(out / "issued_registry.json", issued_files)
    return g.schedule, valid, sums, delays, weights


def historical(base, case, spec, axes):
    root = base / "step3/formal"
    completed = R.read(R4.checked(root, "completed.json", spec["step3"]))
    S.require(case in completed["cases"], "Unregistered historical case")
    def checked(root, name, registry):
        # Only already-issued Step 3 decisions, observations and their signed-off manifests.
        allowed_prefix = (f"issued_old/{case}/", f"issued_new/{case}/")
        manifests = {f"{case}/{f}" for f in ("completed.json", "files.json", "paired.npz")}
        path = root.resolve() / name
        S.require(name in registry and (name in manifests or name.startswith(allowed_prefix))
                  and ".." not in Path(name).parts and path.resolve() == path
                  and R.file_sha(path) == registry[name], f"Unregistered or changed Step 3 receipt: {name}")
        return path

    def bounds(name):
        with np.load(checked(root, name, registry), allow_pickle=False) as z:
            return z["bounds"]

    done = R.read(checked(root, f"{case}/completed.json",
                  {f"{case}/completed.json": completed["cases_sha256"][case]}))
    name = f"{case}/files.json"
    registry = R.read(checked(root, name, {name: done["files_sha256"]}))
    farm = case.rsplit("_", 1)[0]
    new = f"issued_new/{case}"
    old = f"issued_old/{case}/{farm}"
    issue, cap, truth, _, issued = R4.read_requests(
        checked(root, f"{new}/{farm}/requests.npz", registry), None, axes["rated_kw_per_turbine"][farm])
    with np.load(checked(root, f"{old}/requests.npz", registry), allow_pickle=False) as z:
        for k, value in (("issue", issue), ("capacity", cap), ("truth", truth), ("issued", issued)):
            S.require(np.array_equal(z[k], value, equal_nan=True), f"Historical {k} mismatch")
    valid, expected = reference(checked(root, f"{case}/paired.npz", registry), issue, axes)
    S.require((~valid | (issued & np.isfinite(truth))).all(), "Historical scoring mask differs")
    delays = axes["delays_h"]
    sums = np.zeros((len(issue), len(axes["backbones"]), len(delays), 6, len(spec["metrics"])))
    for bb, seed, delay in B.cells(axes, False):
        original = bounds(f"{new}/m30-l30/{farm}/{bb}_{seed}_d{delay}.npz")[:, :, :, 1]
        old_pair = [bounds(f"{old}/b3-k80-w128/{bb}_{seed}_{info}_d{delay}.npz")[:, :, 0, 1]
                    for info in ("LG", "LUG")]
        values = deposited_scores(original, old_pair, truth, cap, valid)
        sums[:, axes["backbones"].index(bb), delays.index(delay)] += np.stack(values, axis=1) / len(axes["seeds"])
    verify_parent(sums, expected, len(axes["seeds"]))
    return issue, valid, sums, delays, {}


def checked_output(out, name, digest):
    root = out.resolve()
    path = root / name
    S.require(root in path.parents and ".." not in Path(name).parts and not Path(name).is_absolute()
              and path == path.resolve() and R.file_sha(path) == digest, f"Changed output: {name}")


def verify_run(out, identity):
    done = R.read(out / "completed.json")
    S.require(done["identity"] == identity and done["status"] == "COMPLETED", "Run identity changed")
    for name, digest in done["files"].items():
        checked_output(out, name, digest)
    return done


def execute(logs, phase):
    S.require(S.parent.text_sha(PROTOCOL.read_bytes()) == SHA, "Step 5 protocol changed")
    spec = R.read(PROTOCOL)
    S.require(S.parent.text_sha(RB.PROTOCOL.read_bytes()) == spec["step2b_protocol"], "Step 2b protocol changed")
    parent = R.read(RB.PROTOCOL)
    code, _ = R.code_identity()
    code.update(step5_protocol=SHA, dependencies={p.name: S.parent.text_sha(p.read_bytes()) for p in
                (Path(__file__), Path(L.__file__), Path(RB.__file__), Path(B.__file__), Path(R4.__file__))})
    base = S.exact_path(logs, "latency_voi_v1", {"latency_voi_v1"})
    top = base / "step5"
    out = top / phase
    out.mkdir(parents=True, exist_ok=True)
    with R.exclusive(out / "run.lock"):
        if (out / "completed.json").exists():
            return verify_run(out, code)
        R.bind(out / "launch.json", dict(identity=code, phase=phase))
        if phase == "select":
            verify_run(top / "smoke", code)
        if phase == "accept":
            verify_run(top / "select", code)
        axes = parent["axes"]
        cases = axes["farms"]
        admitted = None
        if phase == "historical":
            root = base / "step3/formal"
            cases = R.read(R4.checked(root, "completed.json", spec["step3"]))["cases"]
        else:
            admitted = RB.admitted(base, parent)
            if phase == "smoke":
                cases = cases[:1]
        files, gates = {}, {}
        for case in cases:
            dest = out / case
            dest.mkdir(exist_ok=True)
            checkpoint = dest / "checkpoint.json"
            if not checkpoint.exists():
                if phase == "historical":
                    data = historical(base, case, spec, axes)
                else:
                    locked = R.read(top / "select" / case / "weights.json") if phase == "accept" else {}
                    data = development(base, dest, phase, case, spec, parent, admitted, locked)
                issue, valid, sums, delays, weights = data
                arms = spec["arms"][:sums.shape[-2]]
                counts = valid.sum(axis=1)
                result = L.report(issue, counts, sums, arms, axes["backbones"], delays,
                                  spec["metrics"], spec["inference"])
                S.require(phase != "smoke" or result["keys"] > 0, "Empty smoke support")
                packet(dest / "paired.npz", issue=issue, valid=valid, counts=counts, sums=sums,
                       arms=arms, backbones=axes["backbones"], delays=delays, metrics=spec["metrics"])
                R.write(dest / "weights.json", weights)
                R.write(dest / "results.json", result)
                names = ["paired.npz", "results.json", "weights.json"]
                if phase != "historical":
                    names.append("issued_registry.json")
                R.write(checkpoint, dict(identity=code, files={n: R.file_sha(dest / n) for n in names}))
            stamp = R.read(checkpoint)
            S.require(stamp["identity"] == code, "Stale case checkpoint")
            for n, digest in stamp["files"].items():
                checked_output(dest, n, digest)
                files[f"{case}/{n}"] = digest
            files[f"{case}/checkpoint.json"] = R.file_sha(checkpoint)
            gates[case] = R.read(dest / "results.json")["gate"]
            print(f"{phase} {case} complete", flush=True)
        gate = S.overall_gate(gates) if phase == "accept" else phase.upper()
        files["launch.json"] = R.file_sha(out / "launch.json")
        R.write(out / "completed.json", dict(identity=code, status="COMPLETED", gate=gate, farms=gates, files=files))
        return verify_run(out, code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("smoke", "select", "accept", "historical"))
    args = parser.parse_args()
    print(execute(args.logs, args.phase)["gate"])
