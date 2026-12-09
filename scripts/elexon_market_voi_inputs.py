"""Read only the frozen predictions, rosters and paired keys registered by Steps 1–3."""
from pathlib import Path

import numpy as np

from scripts import run_latency_voi_step2 as R
from scripts import latency_voi_step2_lib as S


def checked(root, name, expected):
    root = root.resolve()
    path = root / name
    if root not in path.parents or path != path.resolve() or R.file_sha(path) != expected:
        raise ValueError(f"Receipt path or SHA mismatch: {name}")
    return path


class Archive:
    def __init__(self, logs, case, spec):
        if case not in spec["cases"]:
            raise ValueError("Unregistered case")
        self.case = case
        self.farm, split = case.rsplit("_", 1)
        self.dev = split == "V2"
        base = Path(logs) / "latency_voi_v1"
        self.refs = {}
        if self.dev:
            self.root = base / "step2b/formal"
            self.index = R.read(checked(self.root, "registry.json", spec["anchors"]["step2b"]))
            self.point_root = base / "step1/formal"
            self.point_index = R.read(checked(self.point_root, "registry.json", spec["anchors"]["step1"]))
            self.prefix = "issued_intervals/V2"
            keys = self.arrays(f"marginals/{self.farm}/keys.npz", ["V2_issue", "V2_turbine"], points=True)
            paired = f"{self.prefix}/m30-l30/{self.farm}/paired.npz"
        else:
            self.root = self.point_root = base / "step3/formal"
            done = R.read(checked(self.root, "completed.json", spec["anchors"]["step3"]))
            row = R.read(checked(self.root, f"{case}/completed.json", done["cases_sha256"][case]))
            self.index = self.point_index = R.read(checked(self.root, f"{case}/files.json", row["files_sha256"]))
            self.prefix = f"issued_new/{case}"
            keys = self.arrays(f"{case}/observed_keys.npz", ["issue", "unit"])
            paired = f"{case}/paired.npz"
        self.issue, self.truth, self.roster, self.units, self.cap = self.arrays(
            f"{self.prefix}/{self.farm}/requests.npz", ["issue", "truth", "roster", "units", "capacity"])
        ti, count = self.arrays(paired, ["issue", "count"])
        self.valid = count == 15
        if (not np.array_equal(ti, self.issue) or not np.isin(count, [0, 15]).all()
                or count.shape != self.truth.shape or not np.isfinite(self.truth[self.valid]).all()
                or self.valid.sum() != spec["cases"][case][2] or not np.all(np.diff(ti) == S.HOUR)
                or (self.cap[self.valid.any(axis=1)] <= 0).any()):
            raise ValueError("Inconsistent source keys/support or capacity")
        self.n_points = len(keys[0])
        times, rows = S.index_grid(keys[0], keys[1], self.units)
        self.rows = np.full(self.roster.shape, -1, int)
        keep = np.isin(times, self.issue)
        self.rows[np.searchsorted(self.issue, times[keep])] = rows[keep]
        if ((self.rows < 0) & self.roster & self.valid.any(axis=1)[:, None]).any():
            raise ValueError("Missing announced turbine on original common support")

    def arrays(self, name, fields, points=False):
        root, idx = (self.point_root, self.point_index) if points else (self.root, self.index)
        entry = idx[name]
        sha = entry["sha256"] if isinstance(entry, dict) else entry
        path = checked(root, name, sha)
        self.refs[str(root.name) + "/" + root.parent.name + "/" + name] = sha
        with np.load(path, allow_pickle=False) as z:
            return [z[k] for k in fields]

    def forecasts(self, bb, delay, seeds):
        # Shape [issue, h, LG/LUG, point/lower/upper]. Three operational seed policies are averaged.
        parts = []
        for seed in seeds:
            tag = f"{bb}_{seed}_d{delay}.npz"
            raw, = self.arrays(f"{self.prefix}/m30-l30/{self.farm}/{tag}", ["bounds"])
            bounds = raw[:, :, 1:3, 1, :]
            points = []
            for info in ("LG", "LUG"):
                name = (S.pack_name(self.farm, (bb, seed, info, delay)) if self.dev else
                        f"{self.case}/marginals/{bb}_{seed}_{info}_d{delay}.npz")
                p, = self.arrays(name, ["V2_point" if self.dev else "point"], points=True)
                if p.shape != (self.n_points, 4):
                    raise ValueError("Point rows differ from registered keys")
                p = np.where(self.roster[..., None], p[np.maximum(self.rows, 0)], 0.).sum(axis=1, dtype=float)
                points.append(p)
            parts.append(np.concatenate((np.stack(points, axis=2)[..., None], bounds), axis=3))
        q = np.mean(parts, axis=0)
        if not np.isfinite(q[self.valid]).all() or (q[..., 1][self.valid] > q[..., 2][self.valid]).any():
            raise ValueError("Invalid as-issued farm forecast")
        return np.clip(q, 0., self.cap[:, None, None, None])
