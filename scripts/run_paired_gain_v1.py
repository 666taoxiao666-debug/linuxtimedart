"""Development-only paired station gains, then optional group consistency."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import latency_voi_step1_lib as data
from scripts import run_latency_voi_step1 as source
from scripts import paired_gain_v1 as gain

SEED = 2024
DAY = 24 * data.HOUR


def same_cycle_cut(farm):
    """Mask only the future of the d6 issue cycle. Preserve all history and natural gaps."""
    fresh = farm["tables"][farm["vix"]["d6"]]
    old = farm["tables"][farm["vix"]["d15"]]
    support, _ = data.structural(old["age"])
    support[:, data.OFFSETS <= 0] = True
    cut = dict(fresh)
    cut["current"] = np.where(support, fresh["current"], 0.)
    cut["masks"] = np.where(support, fresh["masks"], 0.)
    farm["tables"][farm["vix"]["S_D"]] = cut


def paired_predictions(farm, backend, folder):
    """One LG and one LUG fit per expanding prefix. Reuse both for all counterfactuals."""
    same_cycle_cut(farm)
    rows = {}
    audit = {}
    for fold in (1, 2, 3, None):
        item = dict(train="mix", kind="oof" if fold else "full", fold=fold,
                    evals=gain.TAGS, seed=SEED)
        fit, tail, evals, cutoffs = source.fit_sets(farm, item)
        # Mix same-cycle truncations into both fits with the same assignment per issue.
        # One assignment per time across both sources, folds and turbines.
        include_cut = np.random.default_rng(SEED + 1).random(len(farm["mix_issue"])) < 1 / len(gain.TAGS)
        for split in (fit, tail):
            positions = np.searchsorted(farm["mix_issue"], split["issue"])
            split["vid"][include_cut[positions]] = farm["vix"]["S_D"]
        std, hist, const, scaler, metadata = source.prefix_inputs(farm, fit)
        for info in ("LG", "LUG"):
            name = f"{info}_{fold or 'final'}"
            print(f"{farm['farm']} {name} fit={len(fit['issue'])} tail={len(tail['issue'])}", flush=True)
            path = folder / name
            path.mkdir()
            preds, meta = backend(farm, dict(item, info=info), std, hist, const, scaler,
                                  fit, tail, evals, path)
            audit[name] = dict(fit=meta, prefix=cutoffs, scaler=metadata,
                               tail_last_label=int(tail["times"].max()) + data.HOUR,
                               first_forecast=int(evals[0][1]["issue"].min()))
            if audit[name]["tail_last_label"] > audit[name]["first_forecast"]:
                raise ValueError(f"Immature early-stopping labels in {name}")
            for key, s in evals:
                split, tag = key.split("@")
                row = rows.setdefault(split, {"sample": s, "LG": {}, "LUG": {}})
                if not np.isfinite(preds[key]).all() or preds[key].shape != s["truth"].shape:
                    raise ValueError(f"Malformed forecasts: {name}/{key}")
                row[info][tag] = preds[key]
    return rows, audit


def inputs(farm, row):
    s = row["sample"]
    issue, turbines = s["issue"], s["turbines"]
    data.check_keys(issue, s["times"])
    keys = np.column_stack([issue, turbines])
    if len(np.unique(keys, axis=0)) != len(keys) or not np.isin(turbines, farm["units"]).all():
        raise ValueError("Duplicate or unregistered turbine at issue")
    rated = farm["rated"]
    raw = farm["rows"][s["idx"][:, -1]]
    # Wind, upwind 3h change, upwind-local difference, local 3h change and missing flags.
    wind = raw[:, [0, 9, 10, 12]]
    weather = np.column_stack([np.nan_to_num(wind, nan=0.) / 10, ~np.isfinite(wind),
                               raw[:, data.FLAG], raw[:, data.POWER] / rated])
    tables = [farm["tables"][farm["vix"][tag]] for tag in gain.TAGS]
    index = s["hidx"][:, -1]
    bit = np.stack([t["masks"][index, 6:10] > 0 for t in tables], axis=1)
    age = np.stack([t["age"][index] for t in tables], axis=1)
    if not np.array_equal(age[:, 0], age[:, -1]) or (bit[:, -1] & ~bit[:, 0]).any():
        raise ValueError("Truncation changed cycle or added observations")
    arrays = dict(issue=issue, turbines=turbines.astype(np.int64), bit=bit,
                  change_kw=s["truth"] - raw[:, data.POWER, None],
                  weather=weather, age=np.repeat(age[:, :, None], 4, axis=2),
                  truth=s["truth"].astype(np.float64) / rated)
    for key, info in (("base", "LG"), ("obs", "LUG")):
        arrays[key] = np.stack([row[info][tag] for tag in gain.TAGS], axis=1) / rated
    for key, value in arrays.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite {key}")
    return {key: torch.from_numpy(v.astype(np.float32) if v.dtype.kind == "f" else v)
            for key, v in arrays.items()}


def matured(batches, next_batch):
    cutoff = next_batch["issue"].min()
    combined = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
    take = combined["issue"] + 5 * data.HOUR <= cutoff
    if not take.any():
        raise ValueError("No mature training rows")
    return {k: v[take] for k, v in combined.items()}


def comparison(issue, difference):
    """Issue-clustered bootstrap of window-weighted MAE differences, in kW."""
    deltas = difference.mean(dim=(1, 2)).numpy().astype(float)
    rows = np.column_stack([deltas, np.ones(len(deltas))])
    days = issue.numpy() // DAY
    _, idx = np.unique(issue.numpy(), return_inverse=True)
    report = {"mean_kw": float(deltas.mean())}
    for name, bins, block in [("days7", days - days.min(), 7), ("issues8", idx, 8)]:
        count = int(bins.max()) + 1
        if count < 2 * block:
            report[name] = None
            continue
        draws = data.block_sums(rows, bins, count, block, 2000, SEED)
        valid = draws[:, 1] > 0
        report[name] = (np.quantile(draws[valid, 0] / draws[valid, 1], [.025, .975]).tolist()
                        if valid.sum() >= 1950 else None)
    return report


def metrics(batch, forecasts, candidate, rated):
    bit = batch["bit"][:, :len(gain.DELAYS)]
    truth = batch["truth"][:, None, :]
    scores = {}
    errors = {}
    for name, prediction in forecasts.items():
        if prediction.shape != bit.shape or not torch.isfinite(prediction).all():
            raise ValueError(f"Invalid {name} prediction")
        error = (prediction - truth).abs() * rated
        errors[name] = error
        split = {}
        for flag in (False, True):
            selected = bit == flag
            count = selected.sum(0)
            total = (selected * error).sum(0)
            split[int(flag)] = [[float(t / n) if n else None for t, n in zip(a, b)]
                                for a, b in zip(total, count)]
        scores[name] = dict(mae_kw=error.mean().item(), by_h_kw=error.mean((0, 1)).tolist(),
                            by_delay_kw=error.mean((0, 2)).tolist(), by_bit_delay_h_kw=split)
    contrasts = {name: comparison(batch["issue"], error - errors[candidate])
                 for name, error in errors.items() if name != candidate}
    return dict(rows=len(bit), covered=bit.sum(0).tolist(), scores=scores, contrasts=contrasts)


def evaluate_gain(train, batches, rated, epochs, folder):
    weights = gain.reference_weights(train)
    predictions = {key: gain.controls(weights, b) for key, b in batches.items()}
    diagnostics = {}
    for arm, strength in [("unpaired", 0.), ("paired", 1.)]:
        model = gain.train_gain(train, strength, epochs, SEED)
        torch.save(model.state_dict(), folder / f"{arm}.pt")
        for split, batch in batches.items():
            power, w, estimated = gain.fuse(model, batch)
            predictions[split][arm] = power[:, :len(gain.DELAYS)]
            if split in source.SPLITS:
                np.savez(folder / f"{split}_{arm}_gain.npz", weight=w.numpy(),
                         gain_kw=estimated.numpy() * rated, cut_bit=batch["bit"][:, -1].numpy(),
                         cut_base_kw=batch["base"][:, -1].numpy() * rated,
                         cut_obs_kw=batch["obs"][:, -1].numpy() * rated)
            actual = gain.realized_gain(batch["base"], batch["obs"], batch["truth"])[..., -1]
            changed = batch["bit"][:, 0].all(-1, keepdim=True) & ~batch["bit"][:, -1]
            diff = estimated - actual
            residual = (diff[:, -1] - diff[:, 0])[changed]
            diagnostics.setdefault(split, {})[arm] = dict(
                pairs=int(changed.sum()), mean_weight=w[:, :-1].mean(0).tolist(),
                gain_mae_kw=float(diff[:, :-1].abs().mean() * rated),
                contrast_mae_kw=float(residual.abs().mean() * rated) if len(residual) else None)
    reports = {s: metrics(batches[s], predictions[s], "paired", rated) for s in source.SPLITS}
    return dict(scores=reports, diagnostics=diagnostics, reference_weights=weights.tolist()), predictions


def passed(report, controls):
    return all(report["contrasts"][key]["days7"] is not None
               and report["contrasts"][key]["days7"][0] > 0 for key in controls)


def run_farm(farm, settings, backend, folder, group=False):
    rows, audit = paired_predictions(farm, backend, folder)
    arrays = {name: inputs(farm, row) for name, row in rows.items()}
    # Keep the gain model frozen from before B3, so B3 can supervise the next stage.
    train = matured([arrays["B1"], arrays["B2"]], arrays["B3"])
    batches = {s: arrays[s] for s in ("B3", "V1", "V2")}
    epochs = 2 if settings["mode"] == "smoke" else 12
    report, forecasts = evaluate_gain(train, batches, farm["rated"], epochs, folder)
    report.update(fits=audit, inputs=farm["inputs"], binding=farm["binding"],
                  train_pairs=int((train["bit"][:, 0].all(-1, keepdim=True) & ~train["bit"][:, -1]).sum()),
                  gain_rows=len(train["issue"]), gain_last_label=int(train["issue"].max()) + 5 * data.HOUR,
                  first_B3=int(batches["B3"]["issue"].min()))
    for name, batch in batches.items():
        batch["fused"] = forecasts[name]["paired"]
        np.savez(folder / f"{name}.npz", issue=batch["issue"].numpy(),
                 turbines=batch["turbines"].numpy(), bit=batch["bit"][:, :len(gain.DELAYS)].numpy(),
                 **{arm: pred.numpy() * farm["rated"] for arm, pred in forecasts[name].items()})
    if group:
        from scripts.group_consistency_v1 import evaluate_group
        report["group"] = evaluate_group(batches, farm, folder, epochs, metrics, matured, passed, SEED)
        if settings["mode"] == "smoke" and report["group"]["decision"] != "NO_COMPLETE_ROSTER":
            report["group"]["decision"] = "SMOKE"
    return report


def prepare_and_run(name, logs, work, protocol, settings, i0, group):
    torch.set_num_threads(2)
    backend = source.lightgbm_backend(protocol, settings, 4)
    print(f"Preparing {name}", flush=True)
    farm = source.prepare_farm(logs, name, protocol, settings, i0)
    folder = work / name
    folder.mkdir()
    report = run_farm(farm, settings, backend, folder, group)
    print(f"Completed {name}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["smoke", "dev"], required=True)
    parser.add_argument("--group", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args(argv)
    protocol = data.lock_protocol(source.PROTOCOL, source.PROTOCOL_SHA256, source.PROTOCOL_SHA256)
    i0 = source.local_json("configs/i0_protocol.json", protocol["pins"]["protocol_files"]["configs/i0_protocol.json"])
    settings = source.settings(protocol, args.mode)
    settings["delays"] = gain.DELAYS
    logs = args.logs.resolve(strict=True)
    dest = args.out.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".paired-") as stage:
        work = Path(stage)
        common = (logs, work, protocol, settings, i0, args.group)
        if args.workers == 1:
            results = {name: prepare_and_run(name, *common) for name in source.FARMS}
        else:
            with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                jobs = {name: pool.submit(prepare_and_run, name, *common) for name in source.FARMS}
                results = {name: job.result() for name, job in jobs.items()}
        passes = [name for name, row in results.items() if args.mode == "dev"
                  and passed(row["scores"]["V2"], ["coverage", "unpaired", "LUG"])]
        record = dict(mode=args.mode, seed=SEED, delays=gain.DELAYS, grid=gain.GRID,
                      torch=torch.__version__, numpy=np.__version__, source=source.code_identity(),
                      git=source.git_identity(),
                      code={p.name: data.text_sha(p.read_bytes()) for p in (
                          Path(__file__), Path(gain.__file__), ROOT / "scripts/group_consistency_v1.py")},
                      passed_farms=passes, farms=results, protocol=source.PROTOCOL_SHA256,
                      decision="SMOKE" if args.mode == "smoke" else ("PASS" if len(passes) >= 2 else "STOP"))
        if args.group:
            passed_groups = [name for name, r in results.items() if r["group"]["decision"] == "PASS"]
            record["group_passed_farms"] = passed_groups
            record["group_decision"] = ("SMOKE" if args.mode == "smoke" else
                                        "PASS" if len(passed_groups) >= 2 else "STOP")
        (work / "results.json").write_text(json.dumps(record, allow_nan=False, indent=2), encoding="utf-8")
        files = {p.relative_to(work).as_posix(): data.file_sha(p) for p in work.rglob("*") if p.is_file()}
        (work / "sha256.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
        work.rename(dest)
    print(record["decision"], dest)


if __name__ == "__main__":
    main()
