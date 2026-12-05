"""Replay registered mixed-delay models on uniformly spaced V1 keys, from the Step 2b checkout."""

import json
import sys
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path.cwd()))
from scripts import prepare_g1_batches as prep
from scripts import prepare_hot_dev as hot
from scripts import run_latency_voi_step1 as one
from scripts import run_latency_voi_step2b as two


def features(logs, farm, issue, units, registered_inputs):
    base = one.HOT_BASE if farm == "HoT" else f"{one.G1_BASE}/{farm}"

    def checked(name):
        rel = f"{base}/{name}"
        return one.L.verified(one.L.exact_path(logs, rel, one.ALLOWED), registered_inputs[rel])

    point_files = [checked(f"points_{i}.npz") for i in range(2)]
    if farm != "HoT":
        meta = two.R.read(checked("prepared.json"))
        with np.load(checked("val.npz"), allow_pickle=False) as val:
            mapping = dict(zip(zip(val["issue"], val["turbines"]), range(len(val["issue"]))))
            keys = [mapping[key] for key in zip(issue, units)]
            x = val["x50"][keys][:, :, one.X50_BASE]
        scaler = meta["scaler"]
        return one.L.decode_rows(x.reshape(-1, 21), scaler["mean"], scaler["scale"]), None, point_files
    with np.load(checked("scada_rows.npz"), allow_pickle=False) as scada:
        hours, names = scada["hours"].astype("datetime64[ns]").astype(np.int64), scada["units"]
        hour_index = np.searchsorted(hours, issue)
        if not np.array_equal(hours[hour_index], issue):
            raise ValueError("HoT window end does not match the issue")
        hidx = hour_index[:, None] + np.arange(-23, 1)
        raw = scada["raw"][units[:, None] * len(hours) + hidx]
    with np.load(checked("upstream_hourly.npz"), allow_pickle=False) as stations:
        if not np.array_equal(stations["hours"].astype("datetime64[ns]").astype(np.int64), hours):
            raise ValueError("HoT station/SCADA axes differ")
        up = stations["raw"][hidx]
    rows = np.concatenate([raw[..., :-1], up, (~np.isfinite(up).all(-1))[..., None], raw[..., -1:]], axis=-1)
    works = one.L.reconstruct_works(two.R.read(checked("construction_boundaries.json")), hot.boundary_examples)
    retro = np.zeros(len(issue), np.float32)
    for u in np.unique(units):
        keep = units == u
        excluded, retro[keep] = hot.window_works(pd.to_datetime(issue[keep], utc=True), *works[names[u]])
        if excluded.any():
            raise ValueError("Unexpected construction window")
    return rows.astype(np.float32).reshape(-1, 21), retro, point_files


def predict(folder, backbone, info, rows, tables, hidx, units, retro):
    meta = two.R.read(folder / "fit.json")
    scale = meta["scaler"]
    std = one.L.apply_scaler(rows, {k: np.asarray(scale[k]) for k in ("fill", "mean", "scale")})
    if not np.isfinite(std).all():
        raise ValueError("Nonfinite forecast inputs")
    hist, const = one.L.standardize_tables(tables, scale["gfs_mean"], scale["gfs_scale"])
    idx = np.arange(len(std)).reshape(-1, 24)
    if backbone == "LightGBM":
        models = [lightgbm.Booster(model_file=str(folder / f"h{h}.txt")) for h in range(1, 5)]
    else:
        cfg = meta["config"]
        model = prep.nd.G1TSMixerModel("N", 51 if retro is not None else 50, None, blocks=cfg["blocks"],
                                       ff_dim=cfg["ff_dim"], dropout=cfg["dropout"], norm_eps=cfg["norm_eps"])
        model.load_state_dict(torch.load(folder / "selected.pt", map_location="cpu", weights_only=True))
        model.eval()
    for d in range(len(tables)):
        vid = np.full(len(units), d)
        if backbone == "LightGBM":
            x = one.L.tree_matrix(std, idx, hist, const, hidx, vid, info, units, retro)
            yield np.column_stack([m.predict(x, num_threads=1) for m in models]).astype(np.float32)
        else:
            base = std[idx]
            nwp = one.L.assemble_gfs(hist, const, hidx, vid)
            x = np.concatenate([base[..., :20], nwp, base[..., 20:]], axis=-1) * one.L.info_mask(info)
            if retro is not None:
                x = np.concatenate([x[..., :-1], np.broadcast_to( retro[:, None, None], x[..., :1].shape),
                                    x[..., -1:]], axis=-1)
            with torch.inference_mode():
                point = model(torch.from_numpy(x), None).reshape(-1, 4).numpy()
            yield (point * scale["scale"][one.L.POWER] + scale["mean"][one.L.POWER]).astype(np.float32)


def main(logs):
    code, dirty = two.identity()
    if dirty or code["commit"] != "6d6865752d829dffcbcd0eeda476f9dae108be47":
        raise ValueError("Use frozen Step 2b checkout")
    torch.set_num_threads(2)
    src = logs / "latency_voi_v1/step1/formal"
    pins = two.pinned(src, {"registry.json": "c492195def6dfcc4af13d135080a97ab28aed9f01ce3c2b6dc1eb1e6cc562ca4"})
    registry = two.R.read(pins["registry.json"])
    def path(name):
        return two.pinned(src, {name: registry[name]["sha256"]})[name]
    spec = two.R.read(two.PROTOCOL)["axes"]
    report = {}
    for farm in spec["farms"]:
        with np.load(path(f"marginals/{farm}/keys.npz"), allow_pickle=False) as z:
            full_issue = z["V1_issue"]
            sample = np.linspace(0, len(full_issue) - 1, 64, dtype=int)
            issue, units = full_issue[sample], z["V1_turbine"][sample]
        report[farm] = {"sample_windows": len(sample), "sample_key_sha256": one.L.key_hash(issue, units), "cells": {}}
        inputs = two.R.read(path(f"inputs/{farm}.json"))["inputs"]
        rows, retro, point_files = features(logs, farm, issue, units, inputs)
        start = issue.min() // one.L.HOUR - 23
        hours = np.arange(start, issue.max() // one.L.HOUR + 1).astype("datetime64[h]")
        hidx = one.window_axes(issue, start)
        reader = one.PointReader(point_files)
        try:
            tables = [one.L.delayed_tables(hours, reader, d, one.CUTOFF, issue.max().astype("datetime64[ns]"))
                      for d in spec["delays_h"]]
        finally:
            reader.close()
        for bb in spec["backbones"]:
            for seed in spec["seeds"]:
                for info in ("LG", "LUG"):
                    prefix = f"fits/{farm}/{bb}/{seed}/{info}_mix"
                    names = ["selected.pt"] if bb == "TSMixer" else [f"h{h}.txt" for h in range(1, 5)]
                    for name in ["fit.json", *names]:
                        path(f"{prefix}/{name}")
                    outputs = predict(src / prefix, bb, info, rows, tables, hidx, units, retro)
                    for d, pred in zip(spec["delays_h"], outputs):
                        key = f"{bb}_{seed}_{info}_d{d}"
                        with np.load(path(two.S.pack_name(farm, (bb, seed, info, d))), allow_pickle=False) as z:
                            ref = z["V1_point"][sample]
                        err = float(np.abs(pred - ref).max())
                        limit = 1e-5 * spec["rated_kw_per_turbine"][farm] if bb == "TSMixer" else 1e-4
                        if not np.isfinite(err) or err > limit:
                            raise ValueError(f"{farm}/{key}: {err} kW exceeds {limit} kW")
                        report[farm]["cells"][key] = err
        print(f"{farm}: {len(report[farm]['cells'])} point comparisons", file=sys.stderr, flush=True)
    print(json.dumps(dict(status="PASS", commit=code["commit"], split="V1", farms=report), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
