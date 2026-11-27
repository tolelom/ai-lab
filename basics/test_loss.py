import unittest

from basics.loss import mean_squared_error
from basics.network import forward, sigmoid
from basics.test_network import INPUTS, XOR, xor_network


class MeanSquaredErrorTest(unittest.TestCase):
    def test_is_zero_when_outputs_match_targets(self) -> None:
        self.assertEqual(mean_squared_error([0, 1, 1, 0], [0, 1, 1, 0]), 0)

    def test_squares_each_difference_then_averages(self) -> None:
        self.assertAlmostEqual(
            mean_squared_error([0.5, 1, 0, 0.8], [1, 1, 1, 1]), 0.3225
        )

    def test_rejects_length_mismatch(self) -> None:
        for outputs, targets in (([0, 0, 0], [1, 1]), ([0, 0], [1, 1, 1])):
            with self.subTest(outputs=outputs, targets=targets):
                with self.assertRaises(ValueError):
                    mean_squared_error(outputs, targets)

    def test_blurry_xor_network_has_larger_loss_than_sharp_one(self) -> None:
        def xor_loss(scale: float) -> float:
            layers = xor_network(scale)
            outputs = [forward(list(x), layers, sigmoid)[0] for x in INPUTS]
            return mean_squared_error(outputs, XOR)

        self.assertGreater(xor_loss(scale=1), xor_loss(scale=10))


if __name__ == "__main__":
    unittest.main()
