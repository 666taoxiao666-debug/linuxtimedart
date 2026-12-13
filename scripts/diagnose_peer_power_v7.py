"""Frozen development errors: descriptive only, never used as model inputs."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_peer_power_v6 as v
from scripts import run_peer_power as v1

RUNS = [
    {
        "previous": "peer_power_v1/0101bdb_r1/train",
        "previous_commit": "0101bdbd09bbf155085b6d1530bcf38037605a1c",
        "previous_completed_sha256": "e5bb3c7cfd74b696153ad1881cfc740a99f8987c54c328843010a83635f28f84"
    },
    {
        "previous": "peer_power_v2/f493ab5_r1/train",
        "previous_completed_sha256": "98882fb4113f479444bda28d2b86a206ffa1f7274b9309a6cf8c3711805a2e88",
        "previous_commit": "f493ab5ec423c41c7e1316a415bd25da911b4cd1"
    },
    {
        "previous": "peer_power_v3/a11fae6_r1/train",
        "previous_commit": "a11fae63fc1db5c12232831d4bf8951eb73f3662",
        "previous_completed_sha256": "8ef5facd06e05a6a2fa3d6a576bc53bb4bfcee432594976388034bc19ee17644"
    },
    {
        "previous": "peer_power_v4/25f99f9_r1/train",
        "previous_completed_sha256": "f2261b61c77da3b0ae508370415e31fe9d48ccd199e48e5dcf5788cec5a0a20b",
        "previous_commit": "25f99f9c5f89c8dee783a805a437d95f10d2e873"
    },
    {
        "previous": "peer_power_v5/ab825b3_r1/train",
        "previous_completed_sha256": "c4af30df52a4e902126289bb5931c397a8349720204382d324886d2cc21a170b",
        "previous_commit": "ab825b323b6d7e5a355c286bca296f379a4e74e3"
    },
    {
        "previous": "peer_power_v6/d2f0780_r1/train",
        "previous_completed_sha256": "1c850b93783874f1a7e6a6481d1b782e51ca01caa0a0ff4739e7073e1746baaf",
        "previous_commit": "d2f07800e363b12307491af1d735693bf1ec9d32"
    }
]


def registered(logs, farm, p, seeds):
    preds = []
    for i, info in enumerate(RUNS):
        d = logs / info["previous"]
        done = v.i0.read(v.i0.checked(d / "completed.json", info["previous_completed_sha256"]))
        if done["identity"]["commit"] != info["previous_commit"] or done["status"] != "COMPLETED" or (d / "failed.json").exists():
            raise ValueError("Foreign or failed input")
        registry = v.i0.read(v.i0.checked(d / "registry.json", done["registry_sha256"]))
        rel = farm + ("/time_V2.npz" if i == 5 else "/V2.npz")
        with np.load(v.i0.checked(d / rel, registry[rel]), allow_pickle=False) as a:
            for key in (("issue", "turbines") if i == 5 else ("issue", "turbines", "truth")):
                if not np.array_equal(p[key], a[key]):
                    raise ValueError(f"Misaligned {farm}/{i}/{key}")
            if not np.array_equal(a["seeds"], seeds) or not np.array_equal(a["horizons"], np.arange(1, 5)):
                raise ValueError("Axis mismatch")
            if i == 5 and not np.array_equal(a["equal"], preds[4]):
                raise ValueError("Wrong fifth round")
            preds.append(a["dynamic" if i == 5 else "candidate"].astype(float))
    return np.stack(preds)


def describe(p, preds, rated):
    y = p["truth"].astype(float)
    anchor = p["anchor"].astype(float).reshape(-1, 1)
    if preds.shape != (6, 3, len(y), 4) or not np.isfinite(preds).all() or not np.isfinite(anchor).all():
        raise ValueError("Invalid data")
    e = preds - y
    shared = (e.min(0) > 0) | (e.max(0) < 0)
    losses = np.abs(e)
    loss = losses[4]
    oracle = np.maximum(e.min(0), -e.max(0)).clip(min=0.)
    corr = np.stack([np.corrcoef(e[:4, s].reshape(4, -1)) for s in range(3)])
    ids, ix, n = np.unique(p["issue"], return_inverse=True, return_counts=True)
    ix = ix.reshape(-1)
    valid = n[ix] >= 3
    common = np.stack([np.stack([np.bincount(ix, weights=x) / n for x in z.T]).T[ix] for z in e[4]])
    delta = y - anchor
    predicted = preds[4] - anchor
    result = dict(rows=len(y), issues=len(n), mae=losses.mean((1, 2, 3)), corr_min=corr.min(),
                  same_side=shared.mean(), same_side_loss=loss[shared].sum()/loss.sum(),
                  convex_oracle_mae=oracle.mean(), common_cohort=valid.mean(),
                  gain_oracle_v2_v4=loss.mean()-np.maximum(np.minimum(e[1], e[3]), -np.maximum(e[1], e[3])).clip(min=0.).mean(),
                  mae_by_lead=losses.mean((1, 2)), share_by_lead=loss.sum((0, 1))/loss.sum(),
                  by_lead=[])
    for h in range(4):
        l = loss[:, :, h]
        signed = e[4, :, :, h]
        thresh = .3 * rated
        large = l >= thresh
        jump = abs(delta[:, h]) >= thresh
        flagged = abs(predicted[:, :, h]) >= thresh
        match = np.sign(delta[:, h]) == np.sign(predicted[:, :, h])
        stats = dict(large_error_share=large.mean(), same_when_large=shared[:, :, h][large].mean(),
                     common_mse=np.square(common[:, valid, h]).sum()/np.square(signed[:, valid]).sum(),
                     jump_share=jump.mean(), jump_loss=l[:, jump].sum()/l.sum(),
                     jump_direction=match[:, jump].mean(),
                     jump_recall=(flagged & match)[:, jump].mean(),
                     jump_amplitude_ratio=abs(predicted[:, jump, h]).mean()/abs(delta[jump, h]).mean(),
                     upward_bias=signed[:, delta[:, h]>=thresh].mean(), downward_bias=signed[:, delta[:, h]<=-thresh].mean(),
                     gain_floor=oracle[:,:,h].mean(), by_current_power=[])
        for lo, hi in [(-np.inf, .1), (.1, .9), (.9, np.inf)]:
            mask = (anchor[:, 0] >= lo*rated) & (anchor[:, 0] < hi*rated)
            stats["by_current_power"].append([mask.mean(), l[:, mask].mean(), l[:, mask].sum()/l.sum()])
        result["by_lead"].append(stats)
    return result


def diagnose(root):
    args = SimpleNamespace(data_root=root, logs=root / "outputs/logs")
    cfg = v.i0.read(v.CONFIG)
    ref = v.i0.read(v.i0.checked(v.parent.PROTOCOL, cfg["parent_protocol_sha256"]))
    feature = v.i0.read(v.i0.checked(v.g.PROTOCOL, ref["g1k_protocol_sha256"]))
    report = {}
    with v.wjb.dev_only():
        v.wjb.guard_controls()
        proto, x1p = v.parent.load_inputs(args, ref, feature)[:2]
        for f, spec in v.x2.farms(x1p).items():
            packs, _, _ = v.wjb.load_dev(args, f, spec, proto, dict(smoke=False))
            v1.check_split(packs, proto["splits"][f])
            p = packs["V2"]
            del packs
            report[f] = describe(p, registered(args.logs, f, p, ref["seeds"]), spec["rated"])
    return v.i0.plain(report)


if __name__ == "__main__":
    print("DIAG", json.dumps(diagnose(Path(sys.argv[1])), allow_nan=False))
