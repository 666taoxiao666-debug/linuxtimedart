"""Run from the frozen Step 2b checkout with the formal log root as argv[1]."""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from scripts import run_latency_voi_step2b as runner


def main(log_root):
    started = time.monotonic()
    code, dirty = runner.identity()
    if dirty or code["commit"] != "6d6865752d829dffcbcd0eeda476f9dae108be47":
        raise ValueError("Use the clean Step 2b runtime checkout")
    if subprocess.check_output(["git", "diff", "--name-only", "HEAD"]).strip():
        raise ValueError("Tracked runtime files differ from HEAD")
    base = log_root / "latency_voi_v1"
    out = base / "step2b/formal"
    lock = runner.pinned(out, {"freeze.json": "75b37f1c655f9130fa2b17f93bccc1cd54181ab3a258956d02bb152aba0b7ac3"})
    freeze = runner.R.read(lock["freeze.json"])
    if code != freeze["identity"]["code"]:
        raise ValueError("Runtime code differs from the freeze")
    refs = runner.pinned(out, freeze["receipts"])
    registry = runner.R.read(refs["v1_registry.json"])
    spec = runner.R.read(runner.PROTOCOL)
    src, allowed, _, _ = runner.admitted(base, spec)
    parents = runner.R.read(src / "registry.json")
    cells = runner.B.cells(spec["axes"], False)
    params = runner.B.Params(**freeze["parameters"])
    receipt = dict(code=code, parameters=vars(params), split="V1", farms={})
    for farm in spec["axes"]["farms"]:
        weights = {}
        for backbone in spec["axes"]["backbones"]:
            names = ["selected.pt"] if backbone == "TSMixer" else [f"h{h}.txt" for h in range(1, 5)]
            for seed in spec["axes"]["seeds"]:
                for info in ("LG", "LUG"):
                    for name in ["fit.json", *names]:
                        path = f"fits/{farm}/{backbone}/{seed}/{info}_mix/{name}"
                        weights[path] = parents[path]["sha256"]
        runner.pinned(src, weights)
        geo = runner.B.Geometry(src, farm, spec, "select", allowed)

        def replay(cell):
            backbone, seed, delay = cell
            key = f"{farm}/{backbone}_{seed}_d{delay}"
            model = freeze["fits"]["files"][key]
            packet_name = f"issued_intervals/V1/{params.tag}/{key}.npz"
            pins = {model: freeze["fits"]["hashes"][model], packet_name: registry[packet_name]}
            paths = runner.pinned(out, pins)
            packet, _ = runner.B.replay(src, allowed, geo, "select", cell, params, runner.R.read(paths[model]))
            with np.load(paths[packet_name], allow_pickle=False) as expected:
                if set(packet) != set(expected.files):
                    raise ValueError(f"{key}: archive fields differ")
                for field, actual in packet.items():
                    if not np.array_equal(actual, expected[field], equal_nan=True):
                        raise ValueError(f"{key}: replay differs in {field}")
            # One (issue, horizon) per cell, before truth availability is assessed.
            issued = int(np.isfinite(packet["bounds"][:, :, 0, 1, 0]).sum())
            if issued == 0:
                raise ValueError(f"{key}: no issued intervals")
            return key, dict(fit=model, issued=issued, fit_sha256=pins[model], packet_sha256=pins[packet_name])

        with ThreadPoolExecutor(max_workers=6) as pool:
            checks = dict(pool.map(replay, cells))
        receipt["farms"][farm] = dict(model_files=weights, cells=checks)
        print(f"{farm}: {len(checks)} exact V1 replays", file=sys.stderr, flush=True)
    receipt.update(status="PASS", elapsed_seconds=round(time.monotonic() - started, 2))
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
