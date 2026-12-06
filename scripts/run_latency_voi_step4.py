"""Step 4 CPU replay of registered, already-issued farm intervals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import latency_voi_step2_lib as S
from scripts import latency_voi_step2b_lib as B
from scripts import latency_voi_step4_lib as L
from scripts import run_latency_voi_step2 as R

PROTOCOL = ROOT / "configs/latency_voi_step4_protocol.json"
PROTOCOL_SHA256 = "6617228db9989096d2c656353cfbc4928701a8d54818971b648e77bcd216a5f8"


def identity():
    shared, dirty = R.code_identity()
    return dict(parent=shared, protocol=PROTOCOL_SHA256,
                files={p.name: S.parent.text_sha(p.read_bytes()) for p in
                       (Path(__file__), Path(B.__file__), Path(L.__file__))}), dirty


def checked(root, name, registry):
    path = S.exact_path(root, name, registry)
    S.require(R.file_sha(path) == registry[name], f"SHA256 mismatch: {name}")
    return path


def read_requests(path, limit, kw):
    with np.load(path, allow_pickle=False) as z:
        issue, cap, truth, due, roster, issued = (
            z[k][:limit] for k in ("issue", "capacity", "truth", "available", "roster", "step2_issued"))
        units = z["units"]
    S.require(len(issue) and np.all(np.diff(issue) == S.HOUR)
              and np.array_equal(units, np.unique(units))
              and roster.shape == (len(issue), len(units)) and roster.dtype == bool
              and np.array_equal(cap, roster.sum(axis=1) * kw)
              and truth.shape == due.shape == issued.shape == (len(issue), 4), "Invalid requests")
    return issue, cap, truth, due, issued


def parent_packet(path, issue, settings, axes):
    with np.load(path, allow_pickle=False) as z:
        S.require(np.array_equal(z["issue"][:len(issue)], issue)
                  and z["arms"].tolist() == list(B.COMPARATORS)
                  and z["metrics"].tolist() == list(B.METRICS)
                  and z["backbones"].tolist() == axes["backbones"], "Invalid paired reference")
        count = z["count"][:len(issue)]
        S.require(count.shape == (len(issue), 4) and np.isin(count, [0, settings]).all(),
                  "Incorrect number of paired parent settings")
        return count > 0, z["sums"][:len(issue)][:, :, :, [0, 3, 2], :]


def run_cell(out, name, token, inputs, window, rule):
    path = out / name
    checkpoint = path.with_suffix(".checkpoint.json")
    if checkpoint.exists():
        stamp = R.read(checkpoint)
        S.require(stamp["token"] == token and R.file_sha(path) == stamp["sha256"], "Changed cell checkpoint")
        return stamp["sha256"]
    issue, cap, truth, due, sources = inputs
    rows = [L.replay(issue, due[:, h], truth[:, h], cap, sources[:, h], window, rule) for h in range(4)]
    arrays = {k: np.stack(values, axis=1) for k, values in
              zip(("bounds", "regime", "weights", "matured"), zip(*rows))}
    R.save_arrays(path, **arrays)
    digest = R.file_sha(path)
    R.write(checkpoint, dict(token=token, sha256=digest))
    return digest


def run_farm(job):
    farm, spec, phase, root, out, parent_files, windows, token = job
    smoke = phase == "smoke"
    split = "V2" if phase == "accept" else "V1"
    axes, ev = spec["axes"], spec["evaluation"]
    prefix = f"issued_intervals/{split}"
    source_prefix = f"{prefix}/{spec['parent']['tag']}/{farm}"
    request = f"{prefix}/{farm}/requests.npz"
    issue, cap, truth, due, issued = read_requests(checked(root, request, parent_files), 240 if smoke else None,
                                                  axes["rated_kw_per_turbine"][farm])
    settings = len(axes["seeds"]) * len(axes["delays_h"])
    paired = f"{source_prefix}/paired.npz"
    valid, old_sums = parent_packet(checked(root, paired, parent_files), issue, settings, axes)
    S.require((~valid | (issued & np.isfinite(truth) & (cap[:, None] > 0))).all(), "Parent support mismatch")
    files, refs, reports = {}, {k: parent_files[k] for k in (request, paired)}, {}
    cells = B.cells(axes, smoke)
    for w in windows:
        sums = np.zeros((*truth.shape, len(axes["backbones"]), len(ev["arms"]), len(ev["metrics"])))
        behavior = {}
        for bb, seed, delay in cells:
            key = f"{bb}_{seed}_d{delay}"
            src = f"{source_prefix}/{key}.npz"
            with np.load(checked(root, src, parent_files), allow_pickle=False) as packet:
                raw = packet["bounds"][:len(issue)]
                S.require(raw.shape == (len(issue), 4, len(B.ARMS), 2, 2), "Wrong parent cell axes")
                sources = raw[:, :, :3, 1, :]
            refs[src] = parent_files[src]
            name = f"{prefix}/w{w}/{farm}/{key}.npz"
            files[name] = run_cell(out, name, token, (issue, cap, truth, due, sources), w, spec["method"])
            b = axes["backbones"].index(bb)
            with np.load(out / name, allow_pickle=False) as z:
                bounds, weights, regime = z["bounds"], z["weights"], z["regime"]
                metric = B.metric(bounds, truth[..., None], np.maximum(1, cap[:, None, None]))
                S.require(np.isfinite(metric[valid]).all(), "Lost a parent scored key")
                sums[:, :, b] += np.where(valid[..., None, None], metric, 0)
                behavior[key] = dict(
                    issued=np.isfinite(bounds[..., 0]).sum(axis=(0, 1)).tolist(),
                    feedback=z["matured"][-1].tolist(),
                    by_regime={str(k): dict(n=int((valid & (regime == k)).sum()),
                                            mean_LUG_weight=weights[valid & (regime == k)].mean(axis=0).tolist()
                                            if (valid & (regime == k)).any() else None) for k in (-1, 0, 1)})
        series = len(cells) // len(axes["backbones"])
        if not smoke:
            S.require(np.allclose(sums[:, :, :, 2:5], old_sums, rtol=1e-12, atol=1e-8),
                      "Step 2b full/LUG/LG scores differ on paired keys")
        paired_name = f"{prefix}/w{w}/{farm}/paired.npz"
        R.save_arrays(out / paired_name, issue=issue, count=valid.astype(np.int32) * series, sums=sums,
                      arms=ev["arms"], backbones=axes["backbones"], metrics=ev["metrics"])
        files[paired_name] = R.file_sha(out / paired_name)
        means = sums / series
        row = dict(n=int(valid.sum()), scheduled=valid.size, support_digest=S.parent.key_hash(valid),
                   means=means[valid].mean(axis=0).tolist() if valid.any() else None, cells=behavior)
        if phase == "accept":
            row["contrasts"], row["pass"] = L.inference(issue, means, valid, ev)
        reports[w] = row
    return farm, reports, files, refs


def verify_freeze(out, code):
    freeze = R.read(out / "freeze.json")
    seal = R.read(out / "selected.json")
    S.require(seal == dict(identity=code, freeze_sha256=R.file_sha(out / "freeze.json"))
              and freeze["identity"] == code, "Invalid select freeze")
    for name in ("v1_candidates.json", "v1_registry.json", "select_inputs.json"):
        checked(out, name, freeze["receipts"])
    return freeze


def execute(args, spec, code, dirty):
    phase = args.phase or "smoke"
    base = S.exact_path(args.logs, "latency_voi_v1", {"latency_voi_v1"})
    path = f"step4/{args.mode}"
    out = S.exact_path(base, path, {path})
    if phase != "smoke":
        S.require(not dirty, "Formal replay requires the reviewed clean checkout")
        name = "step4/smoke/completed.json"
        smoke = R.read(S.exact_path(base, name, {name}))
        S.require(smoke["identity"] == code and smoke["gate"] == "SMOKE" and smoke["status"] == "COMPLETED",
                  "Matching successful smoke required")
    out.mkdir(parents=True, exist_ok=True)
    with R.exclusive(out / "run.lock"):
        if (out / "completed.json").exists():
            raise FileExistsError(f"Completed run: {out}")
        start = time.monotonic()
        try:
            if phase == "select" and (out / "selected.json").exists():
                verify_freeze(out, code)
                return
            windows = spec["method"]["windows"] if phase == "select" else spec["method"]["windows"][:1]
            launch = dict(identity=code, phase=phase)
            if phase == "accept":
                freeze = verify_freeze(out, code)
                windows = [freeze["window"]]
                S.require(windows[0] in spec["method"]["windows"], "Unregistered frozen window")
                launch["freeze_sha256"] = R.file_sha(out / "freeze.json")
            launch_name = "accept_launch.json" if phase == "accept" else "launch.json"
            R.bind(out / launch_name, launch)
            parent = spec["parent"]
            root = S.exact_path(base, parent["path"], {parent["path"]})
            index = "registry.json" if phase == "accept" else "v1_registry.json"
            registry = R.read(checked(root, index, parent))
            token = S.digest([launch, parent[index], windows])
            jobs = [(f, spec, phase, root, out, registry, windows, token) for f in spec["axes"]["farms"]]
            if args.workers == 1:
                products = list(map(run_farm, jobs))
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    products = list(pool.map(run_farm, jobs))
            reports = {w: {farm: rows[w] for farm, rows, _, _ in products} for w in windows}
            files = {k: v for _, _, entries, _ in products for k, v in entries.items()}
            refs = {k: v for _, _, _, entries in products for k, v in entries.items()}
            input_name = f"{phase}_inputs.json"
            R.bind(out / input_name, dict(root=parent["path"], registry_sha256=parent[index], files=refs))
            if phase == "select":
                w = L.select_window(windows, reports)
                R.write(out / "v1_candidates.json", dict(windows=reports, selected=w))
                R.write(out / "v1_registry.json", files)
                receipts = {k: R.file_sha(out / k) for k in (input_name, "v1_candidates.json", "v1_registry.json")}
                R.bind(out / "freeze.json", dict(identity=code, window=w, receipts=receipts, cold_start=True))
                R.bind(out / "selected.json", dict(identity=code, freeze_sha256=R.file_sha(out / "freeze.json")))
                return
            w = windows[0]
            farms = reports[w]
            if phase == "smoke":
                S.require(all(r["n"] > 0 for r in farms.values()), "Empty smoke support")
                gate = "SMOKE"
            else:
                gate = S.overall_gate({farm: r["pass"] for farm, r in farms.items()})
                files.update(freeze["receipts"])
                files.update(R.read(out / "v1_registry.json"))
                for k in ("launch.json", "freeze.json", "selected.json"):
                    files[k] = R.file_sha(out / k)
            ev = spec["evaluation"]
            R.write(out / "results.json", dict(gate=gate, window=w, farms=farms, arms=ev["arms"],
                                               metrics=ev["metrics"], backbones=spec["axes"]["backbones"]))
            (out / "SUMMARY.md").write_text(f"# Step 4 {phase}\n\n{gate}, W={w}\n", encoding="utf-8")
            for k in (input_name, launch_name, "results.json", "SUMMARY.md"):
                files[k] = R.file_sha(out / k)
            R.write(out / "registry.json", files)
            R.write(out / "completed.json", dict(status="COMPLETED", gate=gate, identity=code,
                    results_sha256=files["results.json"], registry_sha256=R.file_sha(out / "registry.json"),
                    elapsed_seconds=time.monotonic() - start, utc=R.utc()))
        except Exception as exc:
            R.write(out / "failed.json", dict(phase=phase, error=repr(exc), utc=R.utc()))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--phase", choices=("select", "accept"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args(argv)
    spec = S.parent.lock_protocol(PROTOCOL, args.protocol_sha256, PROTOCOL_SHA256)
    if (args.mode == "formal") != bool(args.phase):
        parser.error("formal requires --phase; smoke has no --phase")
    execute(args, spec, *identity())


if __name__ == "__main__":
    main()
