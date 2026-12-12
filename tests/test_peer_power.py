import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import run_peer_power as run


class PeerPowerTest(unittest.TestCase):
    def test_leave_one_out_and_pairing(self):
        # Only turbine 2 has both endpoints among the two peers of turbine 1.
        p = np.array([[500., 20., np.nan], [400., 24., 200.]])
        result = run.peer_features(p, [1, 3], 0.5)
        np.testing.assert_allclose(result[1, 0, :7], [112, 88, 288, 1, 4, 1, 0.5])
        self.assertTrue(np.isnan(result[1, 0, 7:9]).all())
        self.assertEqual(result[1, 0, 9], 0)

    def test_future_and_self_changes(self):
        p = np.arange(30.).reshape(6, 5)
        before = run.peer_features(p, [1, 3], 0.5)
        p[4:] = np.nan
        p[:4, 0] += 999
        after = run.peer_features(p, [1, 3], 0.5)
        np.testing.assert_allclose(np.delete(before[:4, 0], 2, axis=1),
                                   np.delete(after[:4, 0], 2, axis=1), equal_nan=True)
        self.assertEqual(before[3, 0, 7], 15)

    def test_insufficient_peers_and_no_wrap(self):
        p = np.array([[90., 12., np.nan, np.nan], [77., 30., 89., 100.]])
        row = run.peer_features(p, [1], 0.5)[0, 0]
        self.assertTrue(np.isnan(row[[0, 1, 2, 4, 5]]).all())
        self.assertAlmostEqual(row[3], 1/3)
        self.assertEqual(row[6], 0)
        with self.assertRaises(ValueError):
            run.peer_features(p, [-1], 0.5)

    def test_hour_end_and_split(self):
        issue = np.array(["2021-06-30T20"], dtype="datetime64[ns]")
        pack = dict(issue=issue, times=issue[:, None] + np.arange(1, 5).astype("timedelta64[h]"),
                    truth=np.ones((1, 4)))
        bounds = dict(V1=["2021-01-01", "2021-07-01"])
        run.check_split({"V1": pack}, bounds)
        pack["times"][0, -1] += np.timedelta64(1, "h")
        with self.assertRaisesRegex(ValueError, "clock"):
            run.check_split({"V1": pack}, bounds)
        pack["times"] = pack["issue"][:, None] + np.arange(1, 5).astype("timedelta64[h]")
        with self.assertRaisesRegex(ValueError, "outside"):
            run.check_split({"V1": pack}, dict(V1=["2021-01-01", "2021-06-30"]))

    def test_reference_rejects_changed_label(self):
        with TemporaryDirectory() as tmp:
            store = run.i0.Store(Path(tmp))
            pack = dict(issue=np.arange(2), turbines=np.array([1, 2]), truth=np.ones((2, 4)))
            for split in run.parent.EVAL:
                store.put(f"Test/{split}.npz", **pack, seeds=[2024], horizons=np.arange(1, 5),
                          B_vec_2024=pack["truth"])
            packs = dict(V1=pack, V2=pack)
            run.reference_arrays(store.root, store.registry, "Test", packs, [2024], "B_vec")
            pack["truth"][0, 0] += 1
            with self.assertRaisesRegex(ValueError, "keys or labels"):
                run.reference_arrays(store.root, store.registry, "Test", packs, [2024], "B_vec")

    @unittest.skipIf(sys.platform == "win32", "Shared paired statistics depend on Linux fcntl")
    def test_seed_loss_precedes_averaging_and_all_seeds_must_win(self):
        y = np.arange(160.).reshape(40, 4)
        pack = dict(issue=np.arange(40).astype("datetime64[h]").astype("datetime64[ns]").astype(np.int64), truth=y)
        candidate = np.stack([y + 1, y - 1, y + 4])
        ref = np.stack([y + 3] * 3)
        cfg = dict(seeds=[1, 2, 3], statistics=dict(block_length=8, replicates=100, seed=2024),
                   minimum_relative_gain=0.01)
        result = run.score(candidate, ref, pack, 2050, cfg)
        self.assertEqual(result["paired"]["gain_kw"], 1)
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
