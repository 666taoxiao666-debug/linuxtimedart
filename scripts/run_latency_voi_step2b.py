"""CPU replay of the frozen Step 2b protocol. Entry points: smoke, formal/select, formal/accept."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import platform
import signal
import sys
import time

if __name__ == "__main__":
    for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import latency_voi_step2b_lib as B
from scripts import run_latency_voi_step2 as R
from scripts import latency_voi_step2_lib as S

PROTOCOL = ROOT / "configs/latency_voi_step2b_protocol.json"
PROTOCOL_SHA256 = "9e3470f2fa062d94eeec38b8e45fd9787eb7bbc6aced2192068bf0e10dd1852e"


def identity():
    shared, dirty = R.code_identity()
    return (
        dict(
            commit=shared["commit"],
            protocol_sha256=PROTOCOL_SHA256,
            parent=shared,
            runner=S.parent.text_sha(Path(__file__).read_bytes()),
            lib=S.parent.text_sha(Path(B.__file__).read_bytes()),
        ),
        dirty,
    )


def pinned(root, pins):
    paths = {}
    for name, value in pins.items():
        path = S.exact_path(root, name, pins)
        S.require(R.file_sha(path) == value, f"Parent digest mismatch: {name}")
        paths[name] = path
    return paths


def admitted(base, spec):
    axes = spec["axes"]
    one, two = spec["inputs"]["step1"], spec["inputs"]["step2"]
    src = S.exact_path(base, "step1/formal", {"step1/formal"})
    old = S.exact_path(base, "step2/formal", {"step2/formal"})
    a, b = pinned(src, one["formal_raw_sha256"]), pinned(old, two["formal_raw_sha256"])
    done = R.read(a["completed.json"])
    S.require(
        done["status"] == "COMPLETED"
        and done["mode"] == "formal"
        and done["gate"]
        and done["code"]["protocol_sha256"] == one["protocol_sha256_lf"]
        and done["registry_sha256"] == one["formal_raw_sha256"]["registry.json"]
        and done["results_sha256"] == one["formal_raw_sha256"]["results.json"],
        "Step 1 identity",
    )
    registry = R.read(a["registry.json"])
    names = {}
    for farm in axes["farms"]:
        names[f"marginals/{farm}/keys.npz"] = True
        for bb, seed, info, delay in S.cell_axes(spec):
            names[S.pack_name(farm, (bb, seed, info, delay))] = False
    for name, keys in names.items():
        S.inspect_archive(S.exact_path(src, name, names), registry[name], S.schema(keys, axes["delays_h"]))
    done = R.read(b["completed.json"])
    freeze = R.read(b["freeze.json"])
    S.require(
        done["status"] == "COMPLETED"
        and done["mode"] == "formal"
        and done["registry_sha256"] == two["formal_raw_sha256"]["registry.json"]
        and done["identity"]["code"]["commit"].startswith(two["run_commit"])
        and done["identity"]["code"]["protocol_sha256"] == two["protocol_sha256_lf"]
        and freeze["parameters"] == dict(power_bins=3, shrinkage_k=80, memory_W=128),
        "Step 2 identity",
    )
    return src, {n: registry[n]["sha256"] for n in names}, old, b


def control_name(split, farm, cell, info):
    bb, seed, d = cell
    return f"issued_intervals/{split}/{farm}/b3-k80-w128/{bb}_{seed}_{info}_d{d}.npz"


class Controls:
    def __init__(self, old, paths, phase, axes, cells):
        self.old = old
        self.split = "V2" if phase == "accept" else "V1"
        registry = R.read(paths["registry.json" if phase == "accept" else "v1_registry.json"])
        self.allowed = {}
        for farm in axes["farms"]:
            names = [f"issued_intervals/{self.split}/{farm}/requests.npz"]
            names.extend(control_name(self.split, farm, c, info) for c in cells for info in axes["infos"])
            self.allowed.update({n: registry[n] for n in names})
        pinned(old, self.allowed)

    def requests(self, g):
        name = f"issued_intervals/{self.split}/{g.farm}/requests.npz"
        with np.load(S.exact_path(self.old, name, self.allowed), allow_pickle=False) as z:
            n = len(g.schedule)
            for k, expected in (
                ("issue", g.schedule),
                ("roster", g.roster),
                ("truth", g.y),
                ("capacity", g.count * g.unit_kw),
                ("available", g.due),
            ):
                S.require(
                    np.array_equal(z[k][:n], expected, equal_nan=True), f"Unpaired Step 2 requests: {k}"
                )
            S.require(np.array_equal(z["units"], g.units), "Mismatched turbine identities")
            return z["issued"][:n]

    def read(self, farm, cell, info, issued):
        name = control_name(self.split, farm, cell, info)
        with np.load(S.exact_path(self.old, name, self.allowed), allow_pickle=False) as z:
            bounds = z["bounds"][: len(issued), :, 0, 1, :]
        S.require(
            np.array_equal(np.isfinite(bounds).all(axis=-1), issued)
            and (bounds[issued, 0] <= bounds[issued, 1]).all(),
            "Invalid archived ACI bounds",
        )
        return bounds


def result_cell(out, phase, token, src, allowed, geo, params, cell, frozen):
    g = geo.field
    bb, seed, delay = cell
    key = f"{g.farm}/{bb}_{seed}_d{delay}"
    prefix = f"issued_intervals/{g.split}/{params.tag}/{key}"
    bounds_name, model_name, marker = [prefix + ext for ext in (".npz", ".fit.json", ".checkpoint.json")]
    if (out / marker).exists():
        check = R.read(out / marker)
        S.require(check["token"] == token, "Checkpoint identity changed")
        S.require(set(check["files"]) == {bounds_name, model_name}, "Invalid checkpoint paths")
        pinned(out, check["files"])
        return key, bounds_name, model_name, check["files"]
    model = None
    if frozen is not None:
        source = frozen["files"][key]
        model = R.read(S.exact_path(out, source, {source}))
    packet, fit = B.replay(src, allowed, geo, phase, cell, params, model)
    R.save_arrays(out / bounds_name, **packet)
    R.write(out / model_name, fit)
    hashes = {n: R.file_sha(out / n) for n in (bounds_name, model_name)}
    R.write(out / marker, dict(token=token, files=hashes))
    return key, bounds_name, model_name, hashes


def metrics_for(data, old, g):
    cap = np.maximum(1, g.unit_kw * g.count[:, None])
    bounds = data["bounds"]
    new = [B.metric(bounds[:, :, j, 1], g.y, cap) for j in range(len(B.ARMS))]
    static = np.stack([B.metric(bounds[:, :, j, 0], g.y, cap) for j in range(len(B.ARMS))], axis=2)
    lg, lug = [B.metric(v, g.y, cap) for v in old]
    return np.stack([new[0], (lg + lug) / 2, *new[1:], lg, lug], axis=2), static


def breakdown(values, valid, bit):
    def row(mask):
        return dict(count=int(mask.sum()), means=values[mask].mean(axis=0).tolist() if mask.any() else None)

    return dict(
        all=row(valid),
        by_h={str(h + 1): row(valid & (np.arange(4) == h)) for h in range(4)},
        by_bit={str(b): row(valid & (bit == b)) for b in (0, 1)},
    )


class Stage:
    def __init__(self, out, spec, phase, inputs, cells, threads, frozen, token):
        src, self.allowed, old, paths = inputs
        self.src, self.out, self.spec, self.phase = src, out, spec, phase
        self.cells, self.threads, self.frozen, self.token = cells, threads, frozen, token
        self.controls = Controls(old, paths, phase, spec["axes"], cells)
        self.geos, self.old_issued, self.registry, self.selected_fits, self.products = {}, {}, {}, {}, {}
        self.domains = {}
        for farm in spec["axes"]["farms"]:
            geo = B.Geometry(src, farm, spec, phase, self.allowed)
            g = geo.field
            self.geos[farm] = geo
            self.old_issued[farm] = self.controls.requests(g)
            name = f"issued_intervals/{g.split}/{farm}/requests.npz"
            R.save_arrays(
                out / name,
                issue=g.schedule,
                units=g.units,
                roster=g.roster,
                capacity=g.count * g.unit_kw,
                truth=g.y,
                available=g.due,
                step2_issued=self.old_issued[farm],
            )
            self.registry[name] = R.file_sha(out / name)

    def evaluate(self, params):
        result, roster, feedback, fit_files, fit_hashes = {}, {}, {}, {}, {}
        objective = []
        for farm, geo in self.geos.items():
            g = geo.field

            def compute(cell):
                return result_cell(
                    self.out, self.phase, self.token, self.src, self.allowed, geo, params, cell, self.frozen
                )

            with ThreadPoolExecutor(max_workers=self.threads) as workers:
                packets = list(workers.map(compute, self.cells))
            old_issued = self.old_issued[farm]
            valid = old_issued & np.isfinite(g.y)
            per_arm = {}
            for key, name, model, hashes in packets:
                fit_files[key], fit_hashes[model] = model, hashes[model]
                self.registry.update(hashes)
                with np.load(self.out / name, allow_pickle=False) as data:
                    emitted = np.isfinite(data["bounds"][..., 1, 0])
                    valid &= emitted.all(axis=-1)
                    per_arm[key] = dict(
                        issued=emitted.sum(axis=(0, 1)).tolist(),
                        scored=(emitted & np.isfinite(g.y[..., None])).sum(axis=(0, 1)).tolist(),
                    )
            domain = S.parent.key_hash(valid)
            S.require(
                self.domains.setdefault(farm, domain) == domain, "Candidate support differs on common keys"
            )
            backs = self.spec["axes"]["backbones"]
            pooled = np.zeros((*valid.shape, len(backs), len(B.COMPARATORS), len(B.METRICS)))
            cells_report = {}
            for cell, (key, name, _, _) in zip(self.cells, packets):
                old = [self.controls.read(farm, cell, info, old_issued) for info in ("LG", "LUG")]
                with np.load(self.out / name, allow_pickle=False) as data:
                    metrics, static = metrics_for(data, old, g)
                    S.require(np.isfinite(metrics[valid]).all(), "Missing paired metric")
                    pooled[:, :, backs.index(cell[0])] += np.where(valid[..., None, None], metrics, 0.0)
                    cells_report[key] = breakdown(metrics, valid, data["bit"])
                    cells_report[key]["static_new_arms"] = breakdown(static, valid, data["bit"])
                    feedback[key] = data["feedback"].tolist()
            series = len(self.cells) // len(backs)
            pooled /= series
            n = int(valid.sum())
            target = int((g.count >= 2).sum()) * 4
            means = pooled[valid].mean(axis=0) if n else None
            counts = dict(
                planned=len(g.schedule) * 4,
                announced=target,
                archived=int(old_issued.sum()),
                archive_row_gaps=int(((g.count >= 2) & ~g.row_ok).sum()) * 4,
                common_scored=n,
                common_fraction=n / target if target else 0.0,
                by_cell=per_arm,
            )
            roster[farm] = counts
            objective.append(
                None
                if means is None
                else dict(
                    score=means[:, :, 0].mean(axis=0),
                    error=np.abs(means[:, :, 1] - 0.9).mean(axis=0),
                    fraction=counts["common_fraction"],
                )
            )
            sums_path = f"issued_intervals/{g.split}/{params.tag}/{farm}/paired.npz"
            R.save_arrays(
                self.out / sums_path,
                issue=g.schedule,
                count=valid.astype(np.int32) * series,
                sums=pooled * series,
                backbones=backs,
                arms=B.COMPARATORS,
                metrics=B.METRICS,
            )
            self.registry[sums_path] = R.file_sha(self.out / sums_path)
            report = dict(
                n=n,
                means=None if means is None else means.tolist(),
                cells=cells_report,
                backbones=backs,
                arms=B.COMPARATORS,
                metrics=B.METRICS,
                support_digest=domain,
            )
            if self.phase == "accept":
                bs = self.spec["evaluation"]["bootstrap"]
                boot = dict(
                    primary_days=bs["primary_calendar_days"],
                    sensitivity_issues=bs["sensitivity_consecutive_issues"],
                    min_populated_days=bs["min_populated_days"],
                    min_distinct_issues=bs["min_scored_issues"],
                    replicates=bs["replicates"],
                    seed=bs["seed"],
                    ci=bs["ci"],
                )
                report["contrasts"], report["pass"] = B.inference(g.schedule, pooled, valid, boot)
            result[farm] = report
        self.selected_fits[params] = dict(files=fit_files, hashes=fit_hashes)
        summary = f"{self.phase}_{params.tag}.json"
        R.write(self.out / summary, dict(farms=result, roster=roster, feedback=feedback))
        self.registry[summary] = R.file_sha(self.out / summary)
        self.products[params] = summary
        if any(m is None for m in objective):
            return None
        return {
            "is": np.mean([m["score"] for m in objective], axis=0).tolist(),
            "error": np.mean([m["error"] for m in objective], axis=0).tolist(),
            "fraction": float(np.mean([m["fraction"] for m in objective])),
        }


def verify_freeze(out, ident):
    freeze = R.read(out / "freeze.json")
    S.require(
        R.read(out / "selected.json") == dict(identity=ident, freeze_sha256=R.file_sha(out / "freeze.json"))
        and freeze["identity"] == ident,
        "Invalid select freeze",
    )
    pinned(out, freeze["receipts"])
    pinned(out, freeze["fits"]["hashes"])
    return freeze


def smoke_checks(geo, fit_index, out):
    points = np.ones((4, 2))
    gate = B.fit_gate(points, np.arange(4.0), np.arange(4), np.zeros(4, bool), 1.0, 30)
    S.require(gate["child"][1]["origins"] == 0 and gate["child"][1]["w"] == 0.5, "Empty-bit fallback")
    R.synthetic_controls()
    for key, rel in fit_index["files"].items():
        farm = geo[key.split("/")[0]]
        for model in R.read(out / rel)["models"]:
            S.require(
                model["history"]["cutoff"] == farm.b3_start
                and model["deployment"]["cutoff"] == farm.field.cutoff,
                "Fit chronology",
            )


def execute(args, spec, code, dirty):
    start = time.monotonic()
    phase = args.phase or "smoke"
    base = S.exact_path(args.logs, "latency_voi_v1", {"latency_voi_v1"})
    output = "step2b/" + args.mode
    out = S.exact_path(base, output, {output})
    ident = dict(
        code=code,
        parents={s: v["formal_raw_sha256"] for s, v in spec["inputs"].items() if s in ("step1", "step2")},
        mode=args.mode,
    )
    if phase != "smoke":
        S.require(not dirty, "Clean reviewed checkout required")
        smoke_path = "step2b/smoke/completed.json"
        path = S.exact_path(base, smoke_path, {smoke_path})
        smoke = R.read(path)
        S.require(
            smoke["identity"] == {**ident, "mode": "smoke"}
            and smoke["status"] == "COMPLETED"
            and smoke["gate"] == "SMOKE",
            "Matching smoke required",
        )
        pinned(path.parent, {n + ".json": smoke[n + "_sha256"] for n in ("registry", "results")})
    out.mkdir(exist_ok=True, parents=True)
    with R.exclusive(out / "run.lock"):
        if (out / "completed.json").exists():
            raise FileExistsError(f"Completed run is immutable: {out}")
        try:
            frozen = None
            if phase == "accept":
                frozen = verify_freeze(out, ident)
                R.bind(
                    out / "accept_launch.json",
                    dict(identity=ident, freeze_sha256=R.file_sha(out / "freeze.json")),
                )
            elif phase == "select" and (out / "selected.json").exists():
                verify_freeze(out, ident)
                return
            if (out / "launch.json").exists():
                S.require(R.read(out / "launch.json")["identity"] == ident, "Launch identity changed")
            else:
                R.write(
                    out / "launch.json",
                    dict(
                        identity=ident,
                        utc=R.utc(),
                        dirty=dirty,
                        threads=args.threads,
                        python=platform.python_version(),
                        numpy=np.__version__,
                    ),
                )
            inputs = admitted(base, spec)
            cells = B.cells(spec["axes"], phase == "smoke")
            token = S.digest([ident, phase, None if frozen is None else R.file_sha(out / "freeze.json")])
            stage = Stage(
                out,
                spec,
                phase,
                inputs,
                cells,
                args.threads,
                None if frozen is None else frozen["fits"],
                token,
            )
            manifest = dict(parent_pins=ident["parents"], step1=inputs[1], controls=stage.controls.allowed)
            input_file = "accept_inputs.json" if frozen is not None else "inputs.json"
            R.bind(out / input_file, manifest)
            if frozen is None:
                rounds = []

                def record(p, knob, options, diag):
                    rounds.append(
                        dict(incumbent=p.tag, knob=knob, options=[a.tag for a in options], metrics=diag)
                    )
                    R.write(out / "v1_rounds.json", rounds)

                if phase == "smoke":
                    best = B.Params()
                    values = {best: stage.evaluate(best)}
                    S.require(values[best] is not None, "Smoke had no paired support")
                    smoke_checks(stage.geos, stage.selected_fits[best], out)
                else:
                    best, values = B.choose(stage.evaluate, record)
                R.write(
                    out / "v1_candidates.json",
                    dict(selected=vars(best), rounds=rounds, metrics={p.tag: m for p, m in values.items()}),
                )
                R.write(out / "v1_registry.json", stage.registry)
                R.write(out / "fit_audit.json", stage.selected_fits[best])
                receipts = {
                    n: R.file_sha(out / n)
                    for n in ("inputs.json", "v1_candidates.json", "v1_registry.json", "fit_audit.json")
                }
                frozen = dict(
                    identity=ident,
                    parameters=vars(best),
                    rounds=len(rounds),
                    fits=stage.selected_fits[best],
                    initial_aci={"alpha": 0.10, "pending": []},
                    receipts=receipts,
                    rules={k: spec[k] for k in ("chronology", "aggregation", "comparisons")},
                )
                R.bind(out / "freeze.json", frozen)
                R.bind(
                    out / "selected.json", dict(identity=ident, freeze_sha256=R.file_sha(out / "freeze.json"))
                )
            else:
                best = B.Params(**frozen["parameters"])
                stage.evaluate(best)
            if phase == "select":
                return
            selected = R.read(out / stage.products[best])
            farms = selected["farms"]
            gate = "SMOKE" if phase == "smoke" else S.overall_gate({f: r["pass"] for f, r in farms.items()})
            R.write(out / "results.json", dict(gate=gate, parameters=vars(best), farms=farms))
            R.write(out / "roster_audit.json", selected["roster"])
            R.write(out / "feedback_audit.json", selected["feedback"])
            (out / "SUMMARY.md").write_text(f"# Step 2b {phase}\n\n{gate}, {best.tag}\n", encoding="utf-8")
            registry = {**R.read(out / "v1_registry.json"), **stage.registry, **frozen["receipts"]}
            names = [
                "results.json",
                "roster_audit.json",
                "feedback_audit.json",
                "SUMMARY.md",
                "launch.json",
                "freeze.json",
                "selected.json",
                input_file,
            ]
            if phase == "accept":
                names.append("accept_launch.json")
            registry.update({n: R.file_sha(out / n) for n in names})
            R.write(out / "registry.json", registry)
            R.write(
                out / "completed.json",
                dict(
                    status="COMPLETED",
                    identity=ident,
                    mode=args.mode,
                    gate=gate,
                    results_sha256=registry["results.json"],
                    registry_sha256=R.file_sha(out / "registry.json"),
                    elapsed_seconds=time.monotonic() - start,
                    utc=R.utc(),
                ),
            )
        except Exception as exc:
            R.write(out / "failed.json", dict(phase=phase, error=repr(exc), utc=R.utc()))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--phase", choices=("select", "accept"))
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--threads", type=int, default=1, choices=range(1, 9))
    args = parser.parse_args(argv)
    spec = S.parent.lock_protocol(PROTOCOL, args.protocol_sha256, PROTOCOL_SHA256)
    if (args.mode == "formal") != bool(args.phase):
        parser.error("formal requires --phase; smoke has no --phase")
    alarm = args.mode == "smoke" and hasattr(signal, "SIGALRM")

    def timeout(*_):
        raise TimeoutError("Smoke exceeded 30 minutes")

    if alarm:
        previous = signal.signal(signal.SIGALRM, timeout)
        signal.alarm(1800)
    try:
        execute(args, spec, *identity())
    finally:
        if alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except TimeoutError:
        sys.exit(124)
