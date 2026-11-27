import unittest

import numpy as np

from quantization.quantize import dequantize, quantize


class QuantizeTest(unittest.TestCase):
    def test_int8_values_stay_in_symmetric_range(self) -> None:
        weights = np.array([[-0.8, 0.1], [0.4, 0.8]])
        q, _ = quantize(weights, bits=8)
        self.assertEqual(q.dtype, np.int8)
        self.assertEqual(q.min(), -127)
        self.assertEqual(q.max(), 127)

    def test_zero_stays_exactly_zero(self) -> None:
        q, scale = quantize(np.array([[0.0, 0.5], [-0.25, 0.0]]), bits=8)
        restored = dequantize(q, scale)
        self.assertEqual(restored[0, 0], 0.0)
        self.assertEqual(restored[1, 1], 0.0)

    def test_round_trip_error_is_at_most_half_a_step(self) -> None:
        rng = np.random.default_rng(0)
        weights = rng.normal(size=(50, 20))
        for bits in (8, 4):
            with self.subTest(bits=bits):
                q, scale = quantize(weights, bits=bits)
                error = np.abs(dequantize(q, scale) - weights)
                self.assertTrue(np.all(error <= scale / 2 + 1e-12))

    def test_per_channel_gives_each_output_column_its_own_scale(self) -> None:
        weights = np.array([[0.01, 1.0], [-0.02, -0.5]])
        _, scale = quantize(weights, bits=8, per_channel=True)
        np.testing.assert_allclose(scale, [0.02 / 127, 1.0 / 127])


if __name__ == "__main__":
    unittest.main()
