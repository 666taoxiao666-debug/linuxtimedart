import unittest
import numpy as np
from scripts import paired_gain_v2 as m
from scripts import run_paired_gain_v2 as runner


def fixture():
    raw = np.arange(3 * 6 * 4, dtype=np.float32).reshape(3, 6, 4)
    return dict(bits=raw > 0, speed=raw, now=raw[:, :, 0], age=raw[:, :, 1],
                stations=np.ones((3, 14)), local=np.ones((3, 8)), LUG=raw + 300, LG=raw + 400)


class PairedV2(unittest.TestCase):
    def test_maturity(self):
        b = {"issue": np.arange(5) * m.data.HOUR}
        kept, _ = runner.mature(b, 7 * m.data.HOUR)
        self.assertEqual(len(kept["issue"]), 3)
        with self.assertRaises(ValueError):
            runner.mature(b, 4 * m.data.HOUR)

    def test_scenarios(self):
        b = fixture()
        for arm, cols in [("repeat", [0, 1, 2, 3, 4, 0]), ("real", range(5)), ("direct", range(6))]:
            np.testing.assert_array_equal(m.design(b, arm)[:, 2], b["speed"][:, cols].ravel())

    def test_single_excludes_base(self):
        b = fixture()
        before = m.design(b, "solo")
        also = m.design(b, "direct")
        b["LG"] += 12
        np.testing.assert_array_equal(m.design(b, "solo"), before)
        self.assertFalse(np.array_equal(m.design(b, "direct"), also))

    def test_no_future_labels_or_current_roster(self):
        b = fixture()
        before = m.design(b, "share")
        b.update(truth=np.zeros((3, 4)), turbines=np.arange(3), local=np.zeros_like(b["local"]))
        np.testing.assert_array_equal(before, m.design(b, "share"))

    def test_complete_noncontiguous(self):
        t = np.array([2, 1, 1])
        self.assertEqual(m.complete(t, [4, 1, 4], [1, 4]).shape, (1, 2))
        with self.assertRaises(ValueError):
            m.complete(t, [4, 1, 1], [1, 4])

    def test_projection(self):
        np.testing.assert_array_equal(m.project([100, 200, 300], [110, 210, 280], [120, 190, 290]),
                                      [110, 200, 290])

    def test_block_sign(self):
        issue = np.arange(60).repeat(3) * m.data.HOUR * 24
        report = m.difference(issue, np.ones(len(issue)))
        self.assertEqual(report["days7"], [1., 1.])
        self.assertEqual(report["issues8"], [1., 1.])

    def test_only_same_farms_pass(self):
        def record(failed):
            contrast = {k: {"days7": [-1 if k == failed else 1, 2]} for k in m.REFERENCES + m.MECHANISMS}
            return dict(V2=dict(contrasts=contrast), group_status="NO_COMPLETE_ROSTER")
        reports = {"a": record("solo"), "b": record("repeat"), "c": record("LUG")}
        outcomes = m.decisions(reports, False)
        self.assertEqual(outcomes["replace"]["decision"], "PASS")
        self.assertEqual(outcomes["full"]["decision"], "STOP")
        self.assertEqual(m.decisions(reports, True)["replace"]["decision"], "SMOKE")

    def test_threshold(self):
        np.testing.assert_array_equal(m.events(np.array([[615, 614, -615, 0]]), np.array([0]), 2050),
                                      [[1, 0, -1, 0]])
