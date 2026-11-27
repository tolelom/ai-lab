import unittest

import numpy as np
import torch
from torch.nn import functional as F

from attention.attention import attention


class AttentionTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.q = rng.normal(size=(5, 8))
        self.k = rng.normal(size=(7, 8))
        self.v = rng.normal(size=(7, 3))

    def test_output_has_one_row_per_query(self) -> None:
        out, weights = attention(self.q, self.k, self.v)
        self.assertEqual(out.shape, (5, 3))
        self.assertEqual(weights.shape, (5, 7))

    def test_weights_of_each_query_sum_to_one(self) -> None:
        _, weights = attention(self.q, self.k, self.v)
        np.testing.assert_allclose(weights.sum(axis=1), np.ones(5))

    def test_query_matching_one_key_reads_its_value(self) -> None:
        keys = np.eye(4) * 10
        values = np.arange(8, dtype=float).reshape(4, 2)
        out, _ = attention(keys[2:3], keys, values)
        np.testing.assert_allclose(out[0], values[2], atol=1e-6)

    def test_masked_positions_get_zero_weight(self) -> None:
        mask = np.ones((5, 7), dtype=bool)
        mask[:, 4:] = False
        _, weights = attention(self.q, self.k, self.v, mask)
        np.testing.assert_array_equal(weights[:, 4:], 0)

    def test_matches_pytorch(self) -> None:
        out, _ = attention(self.q, self.k, self.v)
        expected = F.scaled_dot_product_attention(
            torch.from_numpy(self.q), torch.from_numpy(self.k),
            torch.from_numpy(self.v),
        ).numpy()
        np.testing.assert_allclose(out, expected)


if __name__ == "__main__":
    unittest.main()
