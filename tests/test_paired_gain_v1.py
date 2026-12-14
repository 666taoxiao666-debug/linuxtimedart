"""Regression checks for the development-only gain and count models."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest import mock

import numpy as np
try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("PyTorch is required for the gain and consistency models") from error

from scripts import paired_gain_v1 as gain
from scripts import group_consistency_v1 as group
from scripts import run_paired_gain_v1 as runner
from scripts import run_latency_voi_step1 as source

HOUR = runner.data.HOUR


def tiny_farm():
    """Synthetic issue grid exercising the actual Step 1 splits, GFS masks and LightGBM fits."""
    rng = np.random.default_rng(12)
    hours = np.datetime64("2019-01-01T00") + np.arange(2400)
    units = 3
    rows = rng.normal(5., 1., (units * len(hours), 21)).astype(np.float32)
    rows[:, 19] = 0
    rows[:, 8:19] = np.tile(rows[:len(hours), 8:19], (units, 1))
    rows[:, 20] = 800 + rng.normal(0., 100., len(rows))
    times = np.arange(24, len(hours) - 4, 3)
    idx = (np.arange(units)[:, None, None] * len(hours) + times[None, :, None]
           + np.arange(-23, 1)).reshape(-1, 24)
    index = idx[:, -1]
    issue = hours[index % len(hours)].astype("datetime64[ns]").astype(np.int64)
    s = dict(idx=idx, hidx=idx % len(hours), issue=issue, turbines=index // len(hours),
             times=issue[:, None] + HOUR * np.arange(1, 5),
             truth=rows[index[:, None] + np.arange(1, 5), 20], retrofit=None)
    splits = {}
    for name, lo, hi in [("train", 0, 1440), ("V1", 1440, 1920), ("V2", 1920, 2400)]:
        tick = index % len(hours)
        splits[name] = source.subset(s, (tick >= lo) & (tick + 4 < hi))
    farm = dict(farm="Kelmarsh", splits=splits, hours=hours, hot=False, rows=rows,
                units=np.arange(units), rated=2050., inputs={}, binding={})
    source.attach_gfs(farm, lambda c: np.arange(6.)[:, None] + 1., gain.DELAYS)
    return source.finish(farm, dict(mode="formal", delays=gain.DELAYS))


class GainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_incomplete_training_roster_never_becomes_an_all_turbine_target(self):
        test = {"issue": torch.arange(2) * HOUR}
        batches = {"B3": test, "V1": {"issue": torch.tensor([10 * HOUR])}, "V2": test}
        report = group.evaluate_group(batches, {"units": np.arange(21)}, None, 1,
                                      runner.metrics, runner.matured, runner.passed, 2024)
        self.assertEqual(report["decision"], "NO_COMPLETE_ROSTER")

    def test_shifted_truth_and_duplicate_unit_keys_are_rejected(self):
        farm = tiny_farm()
        sample = farm["splits"]["V1"]
        sample["times"][0, 0] += HOUR
        with self.assertRaisesRegex(ValueError, "timestamps"):
            runner.inputs(farm, {"sample": sample})
        sample["times"][0, 0] -= HOUR
        sample["turbines"][:] = 0
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            runner.inputs(farm, {"sample": sample})

    def test_origin_block_uncertainty_and_sign(self):
        issue = torch.arange(100).repeat_interleave(3) * 24 * HOUR
        diff = torch.ones(300, 5, 4)
        result = runner.comparison(issue, diff)
        self.assertEqual(result["days7"], [1., 1.])
        self.assertEqual(result["issues8"], [1., 1.])
        self.assertFalse(runner.passed({"contrasts": {"x": {"days7": [-1., 1.]}}}, ["x"]))

    def test_weight_errors_and_sign(self):
        y = torch.tensor([[0.]])
        base = torch.tensor([[[100.], [180.]]])
        obs = torch.tensor([[[90.], [120.]]])
        target = gain.realized_gain(base, obs, y)
        self.assertEqual(target[0, 1, 0, -1] - target[0, 0, 0, -1], 50)
        self.assertTrue((target[..., 0] == 0).all())
        error = torch.zeros_like(target)
        pair = torch.ones((1, 1), dtype=torch.bool)
        self.assertEqual(gain.gain_loss(error, target, pair, 1) -
                         gain.gain_loss(error, target, pair, 0), 2500)
        self.assertEqual(gain.gain_loss(error, target, ~pair, 1),
                         gain.gain_loss(error, target, pair, 0))

    def test_future_mask_and_age(self):
        farm = tiny_farm()
        runner.same_cycle_cut(farm)
        original, cut = [farm["tables"][farm["vix"][tag]] for tag in ("d6", "S_D")]
        for key in ("hist", "age", "ok"):
            np.testing.assert_array_equal(cut[key], original[key])
        np.testing.assert_array_equal(cut["current"][:, :6], original["current"][:, :6])
        self.assertTrue((cut["masks"] <= original["masks"]).all())
        self.assertTrue((cut["masks"][:, 6:10] < original["masks"][:, 6:10]).any())

    def test_prediction_uses_no_truth_and_stays_between_forecasts(self):
        x = torch.rand(5, 6, 4)
        batch = dict(weather=torch.randn(5, 10), base=x, obs=1-x,
                     age=x*10, bit=x > .5)
        model = gain.GainNet(gain.gain_features(batch).shape[-1])
        fused, weight, _ = gain.fuse(model, batch)
        self.assertTrue((weight >= 0).all() and (weight <= 1).all())
        self.assertTrue((fused >= torch.minimum(x, 1-x) - 1e-6).all())
        self.assertTrue((fused <= torch.maximum(x, 1-x) + 1e-6).all())
        batch["truth"] = torch.rand(5, 4)
        torch.testing.assert_close(gain.fuse(model, batch)[0], fused)

    def test_purged_meta_training(self):
        old = dict(issue=torch.tensor([0, 1, 2]) * HOUR)
        new = dict(issue=torch.tensor([6 * HOUR]))
        self.assertEqual(runner.matured([old], new)["issue"].tolist(), [0, HOUR])

    def test_complete_groups_and_real_ids(self):
        issue = torch.tensor([3, 1, 2, 1, 1, 3])
        rows = group.complete_groups(issue, 3)
        self.assertEqual(tuple(rows.shape), (1, 3))
        self.assertTrue((issue[rows] == 1).all())
        self.assertEqual(len(group.complete_groups(issue, 21)), 0)
        changes = torch.tensor([615., -615., 614., -614.])
        self.assertEqual(group.classes(changes, 2050).tolist(), [1, 2, 0, 0])

    def test_count_loss_normalizes_by_farm_and_sums_directions(self):
        labels = torch.tensor([[1, 1, 0, 2]])
        probabilities = torch.nn.functional.one_hot(labels, 3).float()
        direct = torch.tensor([.25, .5]).expand(1, 4, 2)
        observed, consistency = group.count_loss(probabilities, direct, labels)
        self.assertAlmostEqual(float(observed), .5)
        self.assertAlmostEqual(float(consistency), .5)

    def test_group_context_is_independent_of_current_and_future_roster(self):
        farm = tiny_farm()
        s = farm["splits"]["V1"]
        issue = s["issue"][10]
        stamps = torch.tensor([issue])
        previous = group.lagged_context(farm, stamps)
        self.assertEqual(previous[0, -1], 1)
        farm["splits"]["V1"] = source.subset(s, s["issue"] < issue)
        torch.testing.assert_close(group.lagged_context(farm, stamps), previous)

    def test_cli_smoke(self):
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            self.skipTest("LightGBM needed only for the integrated fit")
        with tempfile.TemporaryDirectory() as path, mock.patch.object(source, "FARMS", ("Kelmarsh",)), \
                mock.patch.object(source, "prepare_farm", return_value=tiny_farm()):
            out = Path(path) / "smoke"
            runner.main(["--logs", path, "--out", str(out), "--mode", "smoke", "--group"])
            result = json.loads((out / "results.json").read_text())
            self.assertEqual(result["decision"], "SMOKE")
            farm = result["farms"]["Kelmarsh"]
            self.assertEqual(farm["group"]["decision"], "SMOKE")
            self.assertEqual(len(farm["group"]["scores"]["V2"]["scores"]), 4)
            with np.load(out / "Kelmarsh/V2_consistent.npz") as z:
                np.testing.assert_allclose(z["probabilities"].sum(-1), 1., atol=1e-6)
                self.assertTrue((z["count_estimate"].sum(-1) <= 3.00001).all())
            self.assertLessEqual(farm["gain_last_label"], farm["first_B3"])
            self.assertGreater(farm["train_pairs"], 0)
            self.assertLessEqual(farm["group"]["last_label"], farm["group"]["first_V1"])
            for fit in farm["fits"].values():
                self.assertLessEqual(fit["tail_last_label"], fit["first_forecast"])
            self.assertEqual(len(farm["scores"]["V2"]["scores"]), 7)
            with np.load(out / "Kelmarsh/V2.npz") as z:
                self.assertEqual(z["paired"].shape, (len(z["issue"]), 5, 4))
                with np.load(out / "Kelmarsh/V2_paired_gain.npz") as diag:
                    recon = z["LG"] + diag["weight"][:, :-1] * (z["LUG"] - z["LG"])
                    np.testing.assert_allclose(z["paired"], recon, atol=.0005)
            for rel, digest in json.loads((out / "sha256.json").read_text()).items():
                self.assertEqual(runner.data.file_sha(out / rel), digest)


if __name__ == "__main__":
    unittest.main()
