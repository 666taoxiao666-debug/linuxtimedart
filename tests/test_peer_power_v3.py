import hashlib
import unittest

import numpy as np

from scripts import run_peer_power_v3 as v3

CFG = {"minimum_peer_fraction": .5, "lag_hours": [1, 3]}


class TestCombined(unittest.TestCase):
    def setUp(self):
        self.base = np.arange(36, dtype=np.float32).reshape(6, 6)
        self.blocks = np.arange(120, dtype=np.float32).reshape(6, 20)
        self.blocks[0, [1, 11]] = np.nan
        self.expected = {}
        for tag, start in (("v2", 0), ("v1", 10)):
            prior = np.insert(self.base, [-1] * 10, self.blocks[:, start:start + 10], axis=1)
            self.expected[tag] = hashlib.sha256(prior.tobytes()).hexdigest()

    def test_preserves_both_prior_matrices_and_categorical_id(self):
        full, recovered = v3.stack_checked(self.base, self.blocks, self.expected)
        np.testing.assert_array_equal(full[:, :-21], self.base[:, :-1])
        np.testing.assert_array_equal(full[:, -1], self.base[:, -1])
        np.testing.assert_array_equal(full[:, -21:-1], self.blocks)
        self.assertEqual(recovered, self.expected)

    def test_column_or_row_shift_fails(self):
        for col, tag in ((2, "v2"), (16, "v1")):
            wrong = self.blocks.copy()
            wrong[:, col] = np.roll(wrong[:, col], 1)
            with self.assertRaisesRegex(ValueError, tag):
                v3.stack_checked(self.base, wrong, self.expected)

    def test_missing_block_fails_even_in_smoke(self):
        with self.assertRaisesRegex(ValueError, "dimensions"):
            v3.stack_checked(self.base, self.blocks[:, :-1], None)
        self.blocks[:, 10] = np.nan
        with self.assertRaisesRegex(ValueError, "v1"):
            v3.stack_checked(self.base, self.blocks, None)

    def test_blocks_keep_separate_rosters_and_are_causal(self):
        xy = np.array([[0., 0.], [0., 1.], [0., -1.], [1., 0.]])
        power = np.arange(24., dtype=float).reshape(6, 4)
        obs = dict(power=power, wind=power + 1, p10=power + 2, w10=power + 3)
        obs["w10"][4, 1:] = np.nan
        direction = np.zeros(6)
        before = v3.combined_features(obs, xy, direction, CFG)
        self.assertTrue(np.isnan(before[4, 0, :10]).all())
        np.testing.assert_allclose(before[4, 0, [10, 14, 17]], [18., 4., 12.])
        for arr in obs.values():
            arr[5] = np.nan
        after = v3.combined_features(obs, xy, direction, CFG)
        np.testing.assert_array_equal(before[:5], after[:5])
