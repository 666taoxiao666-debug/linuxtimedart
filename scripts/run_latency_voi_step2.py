"""CPU-only Step 2 archive replay. Run smoke, formal/select, then formal/accept."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import latency_voi_step2_lib as L

PROTOCOL = ROOT / "configs/latency_voi_step2_protocol.json"
PROTOCOL_SHA256 = "8713b2fb524222037dd95ae86d02fbbd9f4bb6007b6dc3abec29c923c0588fe5"
file_sha = L.parent.file_sha


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(tmp, path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def code_identity():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()
    code = dict(commit=git("rev-parse", "HEAD"), protocol_sha256=PROTOCOL_SHA256,
                runner=L.parent.text_sha(Path(__file__).read_bytes()),
                lib=L.parent.text_sha(Path(L.__file__).read_bytes()),
                shared_lib=L.parent.text_sha(Path(L.parent.__file__).read_bytes()))
    return code, bool(git("status", "--porcelain", "--untracked-files=normal"))


@contextmanager
def exclusive(path):
    # OS releases the advisory lock even on supervisor kill. The marker is intentionally persistent.
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def bind(path, data):
    if path.exists():
        L.require(read(path) == data, f"Identity mismatch: {path.name}")
    else:
        write(path, data)


def check_freeze(out, identity):
    freeze = read(out / "freeze.json")
    seal = read(out / "selected.json")
    L.require(seal == dict(freeze_sha256=file_sha(out / "freeze.json"), identity=identity)
              and freeze["identity"] == identity
              and freeze["candidates_sha256"] == file_sha(out / "v1_candidates.json")
              and freeze["v1_registry_sha256"] == file_sha(out / "v1_registry.json")
              and freeze["v1_roster_sha256"] == file_sha(out / "v1_roster_audit.json")
              and freeze["initial_aci"] == {"alpha": .1, "pending": []}, "Invalid V1 freeze")
    return freeze


def worker_init(context):
    global _CONTEXT
    _CONTEXT = context


def worker(cell):
    root, allowed, g, param, common, folder, token = _CONTEXT
    back, seed, info, delay = cell
    name = f"{back}_{seed}_{info}_d{delay}.npz"
    path = folder / name
    marker = path.with_suffix(".json")
    if marker.exists():
        receipt = read(marker)
        L.require(receipt == dict(identity=token, sha256=file_sha(path)), "Checkpoint mismatch")
    else:
        train, current, finite = L.load_cell(root, allowed, g, cell)
        packet = L.replay(g, cell, param, train, current, finite, common)
        save_arrays(path, **packet)
        write(marker, dict(identity=token, sha256=file_sha(path)))
    return name


def run_cells(context, cells, threads):
    if threads == 1:
        worker_init(context)
        return [worker(c) for c in cells]
    method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    pool = ProcessPoolExecutor(max_workers=threads, mp_context=multiprocessing.get_context(method),
                               initializer=worker_init, initargs=(context,))
    try:
        return list(pool.map(worker, cells, chunksize=1))
    except TimeoutError:
        # Python <3.14 has no public terminate_workers. Linux's smoke watchdog must remain a hard cap.
        for proc in list(pool._processes.values()):
            proc.terminate()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def disaggregate(metric, valid, support, regime, count):
    def summary(mask):
        return dict(n=int(mask.sum()), means=metric[mask].mean(axis=0).tolist() if mask.any() else None)
    result = dict(all=summary(valid), horizons={}, coverage={}, roster_size={})
    for h in range(4):
        mask = valid.copy()
        mask[:, np.arange(4) != h] = False
        result["horizons"][str(h + 1)] = summary(mask)
    for bit in (0, 1):
        result["coverage"][str(bit)] = summary(valid & (regime == bit))
    for size in np.unique(count[valid.any(axis=1)]):
        result["roster_size"][str(size)] = summary(valid & (count[:, None] == size))
    result["child_lt20"] = int((valid & (support[..., 1] < 20)).sum())
    result["parent_fallback"] = int((valid & (support[..., 2] != 0)).sum())
    result["empty_child"] = int((valid & (support[..., 1] == 0)).sum())
    return result


def summarize(out, folder, names, cells, g, common, accept, spec):
    valid = common & np.isfinite(g.y)
    backs = spec["axes"]["backbones"]
    pooled = np.zeros((*valid.shape, len(backs), 3, 2, 5))
    consumed, detail, entries = {}, {}, {}
    sparse = 0
    for name, cell in zip(names, cells):
        path = folder / name
        marker = path.with_suffix(".json")
        entries[path.relative_to(out).as_posix()] = read(marker)["sha256"]
        entries[marker.relative_to(out).as_posix()] = file_sha(marker)
        with np.load(path, allow_pickle=False) as data:
            metric = L.metrics(data["bounds"], g.y, g.count * g.unit_kw)
            L.require(np.isfinite(metric[valid]).all(), "Incomplete paired cells")
            pooled[:, :, backs.index(cell[0])] += np.where(valid[..., None, None, None], metric, 0.)
            detail[name] = disaggregate(metric, valid, data["support"], data["regime"], g.count)
            sparse += detail[name]["child_lt20"]
            consumed[name] = data["consumed"].tolist()
    per_back = len(cells) // len(backs)
    pooled /= per_back
    means = pooled[valid].mean(axis=0) if valid.any() else None
    errors = np.abs(means[:, :, 1, 1] - .90) if means is not None else None
    # V1 gives each horizon equal weight within backbone, retaining the protocol's pooled hit-rate definition.
    selection_is = None
    if all(valid[:, h].any() for h in range(4)):
        selection_is = np.mean([pooled[:, h][valid[:, h]][:, :, :, 1, 0].mean(axis=0)
                                for h in range(4)], axis=0).mean(axis=0).tolist()
    result = dict(backbones=backs, methods=L.METHODS, modes=L.MODES,
                  metrics=["normalized_IS", "hit", "normalized_width", "IS_kW", "width_kW"],
                  mean=None if means is None else means.tolist(), cells=detail, cell_count=per_back,
                  eligible=int(valid.sum()), support_digest=L.parent.key_hash(valid))
    ranges = {}
    for back in backs:
        values = []
        for seed in sorted({cell[1] for cell in cells}):
            records = [detail[n]["all"]["means"] for n, c in zip(names, cells) if c[:2] == (back, seed)]
            if records and records[0] is not None:
                values.append(np.mean(records, axis=0))
        ranges[back] = [np.min(values, axis=0).tolist(), np.max(values, axis=0).tolist()] if values else None
    result["seed_ranges"] = ranges
    if accept:
        rows = pooled[..., 1, :2]
        for key, by_day in (("days7", True), ("issues8", False)):
            result[key] = L.paired_bootstrap(g.schedule, rows, valid, spec["evaluation"]["bootstrap"], by_day)
        result["pass"] = L.farm_gate(result["days7"], errors)
    intended = int((g.count >= 2).sum()) * 4
    objective = None if selection_is is None else dict(
        **{"is": selection_is}, error=errors.mean(axis=0).tolist(),
        fraction=float(common.sum()) / intended, sparse=sparse, paired=int(valid.sum()) * len(cells))
    return result, objective, consumed, entries


def synthetic_controls():
    fb = L.Feedback()
    bounds = np.tile([0., 1.], (3, 1))
    fb.enqueue(4, 1, bounds, 0)
    fb.mature(3, [2.])
    L.require(fb.consumed == 0, "Premature feedback")
    fb.mature(4, [2.])
    L.require(fb.consumed == 1 and np.allclose(fb.alpha, .091), "Late feedback")
    r = L.scenario_ranks(np.ones((20, 2)), np.arange(20), np.full(20, .05))
    L.require(np.array_equal(r[:, 0], np.arange(51)), "PIT tie order")
    groups = L.announced_rosters(np.array([24 * L.HOUR]), np.array([0, 0]), np.array([1, 2]),
                                 np.array([[1] * 4, [25 * L.HOUR] * 4]), np.array([1, 2]))
    L.require(not groups, "Incomplete mature roster")


class Stage:
    def __init__(self, root, out, spec, phase, identity, allowed, threads):
        self.out, self.root, self.spec = out, root, spec
        self.phase, self.identity, self.allowed, self.threads = phase, identity, allowed, threads
        self.cells = L.cell_axes(spec, phase == "smoke")
        self.farms, self.common, self.audit, self.entries = {}, {}, {}, {}
        self.summaries, self.template_ids = {}, {}
        for farm in spec["axes"]["utc_edges"]:
            g = L.Farm(root, spec, farm, phase, allowed)
            good, supported = L.shared_domain(root, allowed, g, self.cells)
            self.common[farm] = common = good & supported
            self.farms[farm] = g
            self.template_ids[farm] = g.template_id
            path = out / "issued_intervals" / g.split / farm / "requests.npz"
            save_arrays(path, issue=g.schedule, units=g.units, roster=g.roster, capacity=g.count * g.unit_kw,
                        archive_complete=good, supported=supported, issued=common, truth=g.y, available=g.due)
            self.entries[path.relative_to(out).as_posix()] = file_sha(path)
            intended = g.count >= 2
            self.audit[farm] = dict(hours=len(g.schedule), insufficient_roster=int((~intended).sum()),
                                    requested=int(intended.sum()), by_horizon={})
            for h in range(4):
                gap = intended & ~good[:, h]
                a = self.audit[farm]["by_horizon"][str(h + 1)] = dict(
                    archive_gap=int(gap.sum()), template_shortfall=int((good[:, h] & ~supported[:, h]).sum()),
                    replayable=int(common[:, h].sum()), missing_truth=int((common[:, h] & ~np.isfinite(g.y[:, h])).sum()),
                    scored=int((common[:, h] & np.isfinite(g.y[:, h])).sum()),
                    units_in_gapped_requests={str(int(u)): int(n) for u, n in
                                              zip(g.units, g.roster[gap].sum(axis=0)) if n})
                # Current bit can be unknown on archive gaps. Expose counts by observed regime and delay.
                a["by_delay_bit"] = {}
                for delay, bits in g.bits[g.split].items():
                    tag = np.full(len(g.schedule), -1, np.int8)
                    for members, ticks in g.groups.items():
                        ticks = np.asarray(ticks)
                        full = ticks[g.row_ok[ticks]]
                        if len(full):
                            tag[full] = L.field_bit(bits[:, h], g.rows[np.ix_(full, members)])
                    a["by_delay_bit"][str(delay)] = {
                        str(b): [int((intended & (tag == b)).sum()), int((common[:, h] & (tag == b)).sum()),
                                 int((common[:, h] & (tag == b) & np.isfinite(g.y[:, h])).sum())]
                        for b in (-1, 0, 1)}

    def evaluate(self, p):
        metrics, reports, feedback = [], {}, {}
        for farm, g in self.farms.items():
            folder = self.out / "issued_intervals" / g.split / farm / p.tag()
            common = self.common[farm]
            token = L.digest([self.identity, self.phase, p.tag(), farm, L.parent.key_hash(common)])
            names = run_cells((self.root, self.allowed, g, p, common, folder, token), self.cells, self.threads)
            report, objective, consumed, entries = summarize(
                self.out, folder, names, self.cells, g, common, self.phase == "accept", self.spec)
            metrics.append(objective)
            feedback[farm], reports[farm] = consumed, report
            self.entries.update(entries)
        # Store candidate reports on disk to keep full-resolution runs within memory limits.
        path = self.out / f"{self.phase}_{p.tag()}.json"
        write(path, dict(farms=reports, feedback=feedback))
        self.entries[path.name] = file_sha(path)
        self.summaries[p] = path
        if any(m is None for m in metrics):
            return None
        objective = {k: np.mean([m[k] for m in metrics], axis=0).tolist() for k in ("is", "error", "fraction")}
        objective["sparse"] = sum(m["sparse"] for m in metrics) / sum(m["paired"] for m in metrics)
        return objective


def finish(out, stage, selected, mode, start):
    best = read(stage.summaries[selected])
    gate = "SMOKE" if mode == "smoke" else L.overall_gate({f: v["pass"] for f, v in best["farms"].items()})
    if mode == "smoke":
        L.require(all(r["eligible"] > 0 for r in best["farms"].values()), "Smoke had no scored request")
        synthetic_controls()
    write(out / "results.json", dict(mode=mode, gate=gate, parameters=asdict(selected), farms=best["farms"]))
    write(out / "roster_audit.json", stage.audit)
    write(out / "feedback_audit.json", best["feedback"])
    (out / "SUMMARY.md").write_text(
        f"# Step 2 {mode}\n\nGate: {gate}. Parameters: {selected.tag()}.\n\n" +
        "\n".join(f"- {f}: {v['eligible']} paired issue/horizon cells." for f, v in best["farms"].items()) + "\n",
        encoding="utf-8")
    registry = dict(stage.entries)
    if mode == "formal":
        registry.update(read(out / "v1_registry.json"))
    files = ["results.json", "roster_audit.json", "feedback_audit.json", "SUMMARY.md", "launch.json",
             "inputs.json", "v1_candidates.json", "freeze.json", "selected.json", "v1_registry.json",
             "v1_roster_audit.json"]
    if mode == "formal":
        files.append("accept_launch.json")
    registry.update({f: file_sha(out / f) for f in files})
    write(out / "registry.json", registry)
    write(out / "completed.json", dict(status="COMPLETED", mode=mode, gate=gate, identity=stage.identity,
                                       results_sha256=registry["results.json"], registry_sha256=file_sha(out / "registry.json"),
                                       elapsed_seconds=time.monotonic() - start, utc=utc()))


def execute(args, spec, code, dirty, start):
    logs = Path(args.logs).absolute()
    parent_name, output_name = "latency_voi_v1/step1/formal", f"latency_voi_v1/step2/{args.mode}"
    root = L.exact_path(logs, parent_name, {parent_name})
    out = L.exact_path(logs, output_name, {output_name})
    if args.mode == "formal":
        L.require(not dirty or args.allow_dirty, "Formal requires clean worktree or --allow-dirty")
        smoke_name = "latency_voi_v1/step2/smoke/completed.json"
        smoke_path = L.exact_path(logs, smoke_name, {smoke_name})
        smoke = read(smoke_path)
        L.require(smoke["status"] == "COMPLETED" and smoke["mode"] == "smoke"
                  and smoke["identity"]["code"] == code, "Matching smoke required")
        for name in ("registry", "results"):
            rel = f"latency_voi_v1/step2/smoke/{name}.json"
            L.require(file_sha(L.exact_path(logs, rel, {rel})) == smoke[name + "_sha256"],
                      "Smoke receipt checksum mismatch")
    phase = args.phase if args.mode == "formal" else "smoke"
    out.mkdir(parents=True, exist_ok=True)
    with exclusive(out / "run.lock"):
        if (out / "completed.json").exists():
            raise FileExistsError(f"Completed run is immutable: {out}")
        try:
            allowed = L.admit(root, spec)
            inputs = dict(receipts=spec["input"]["sha256_raw"], archives=allowed)
            identity = dict(code=code, inputs=L.digest(inputs), mode=args.mode)
            if args.mode == "formal":
                L.require(smoke["identity"]["inputs"] == identity["inputs"], "Smoke input mismatch")
            bind(out / "inputs.json", inputs)
            launch_path = out / "launch.json"
            if launch_path.exists():
                L.require(read(launch_path)["identity"] == identity, "Launch identity mismatch")
            else:
                L.require(phase != "accept", "Missing formal selection")
                write(launch_path, dict(identity=identity, created=utc(), threads=args.threads, dirty=dirty,
                                        python=platform.python_version(), numpy=np.__version__))
            if phase == "accept":
                frozen = check_freeze(out, identity)
                bind(out / "accept_launch.json", dict(identity=identity, freeze_sha256=file_sha(out / "freeze.json")))
            elif (out / "selected.json").exists():
                check_freeze(out, identity)
                if phase == "select":
                    return
            stage = Stage(root, out, spec, phase, identity, allowed, args.threads)
            if phase == "accept":
                L.require(stage.template_ids == frozen["train_index_digests"], "Frozen train indices differ")
                picked = L.Parameters(**frozen["parameters"])
                stage.evaluate(picked)
            else:
                rounds = []
                def record(n, incumbent, diag, grid):
                    rounds.append(dict(round=n, incumbent=asdict(incumbent), diagnostics=diag,
                                       grid=[asdict(c) for c in grid], rule=spec["selection"]["objective"]))
                    write(out / "v1_rounds.json", rounds)
                if phase == "select":
                    picked, scores = L.select(stage.evaluate, record)
                else:
                    picked = L.Parameters()
                    scores = {picked.tag(): stage.evaluate(picked)}
                write(out / "v1_candidates.json", dict(rounds=rounds, metrics=scores, selected=asdict(picked)))
                write(out / "v1_registry.json", stage.entries)
                write(out / "v1_roster_audit.json", stage.audit)
                frozen = dict(parameters=asdict(picked), identity=identity, train_index_digests=stage.template_ids,
                              templates=spec["templates"], roster_rule=spec["asof"]["rule"],
                              initial_aci=dict(alpha=.10, pending=[]), candidates_sha256=file_sha(out / "v1_candidates.json"),
                              v1_registry_sha256=file_sha(out / "v1_registry.json"),
                              v1_roster_sha256=file_sha(out / "v1_roster_audit.json"))
                bind(out / "freeze.json", frozen)
                bind(out / "selected.json", dict(freeze_sha256=file_sha(out / "freeze.json"), identity=identity))
            if phase != "select":
                finish(out, stage, picked, args.mode, start)
        except Exception as exc:
            write(out / "failed.json", dict(phase=phase, utc=utc(), error=repr(exc)))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", required=True, choices=["smoke", "formal"])
    parser.add_argument("--phase", choices=["select", "accept"])
    parser.add_argument("--threads", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)
    spec = L.parent.lock_protocol(PROTOCOL, args.protocol_sha256, PROTOCOL_SHA256)
    if (args.mode == "formal") != bool(args.phase):
        parser.error("formal requires --phase; smoke has no --phase")
    start = time.monotonic()
    def timeout(*_):
        raise TimeoutError("Smoke exceeded 30 minutes")
    alarm = args.mode == "smoke" and hasattr(signal, "SIGALRM")
    if alarm:
        previous = signal.signal(signal.SIGALRM, timeout)
        signal.alarm(1800)
    try:
        code, dirty = code_identity()
        execute(args, spec, code, dirty, start)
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
