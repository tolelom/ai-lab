import itertools
import unittest
from collections.abc import Callable

from basics.perceptron import and_gate, nand_gate, neuron, or_gate, xor_gate

INPUTS = [(0, 0), (0, 1), (1, 0), (1, 1)]


class NeuronTest(unittest.TestCase):
    def test_fires_when_weighted_sum_is_positive(self) -> None:
        self.assertEqual(neuron(1, 0, 0.6, 0.2, -0.5), 1)

    def test_stays_off_when_weighted_sum_is_zero_or_negative(self) -> None:
        self.assertEqual(neuron(0, 1, 0.6, 0.2, -0.5), 0)
        self.assertEqual(neuron(1, 1, 0.3, 0.2, -0.5), 0)


class GateTest(unittest.TestCase):
    def assert_truth_table(
        self, gate: Callable[[int, int], int], expected: list[int]
    ) -> None:
        for (x1, x2), want in zip(INPUTS, expected):
            with self.subTest(gate=gate.__name__, x1=x1, x2=x2):
                self.assertEqual(gate(x1, x2), want)

    def test_and(self) -> None:
        self.assert_truth_table(and_gate, [0, 0, 0, 1])

    def test_or(self) -> None:
        self.assert_truth_table(or_gate, [0, 1, 1, 1])

    def test_nand(self) -> None:
        self.assert_truth_table(nand_gate, [1, 1, 1, 0])

    def test_xor(self) -> None:
        self.assert_truth_table(xor_gate, [0, 1, 1, 0])


class SingleNeuronLimitTest(unittest.TestCase):
    GRID = [x / 2 for x in range(-6, 7)]

    def find_params(
        self, expected: list[int]
    ) -> tuple[float, float, float] | None:
        for w1, w2, b in itertools.product(self.GRID, repeat=3):
            outputs = [neuron(x1, x2, w1, w2, b) for x1, x2 in INPUTS]
            if outputs == expected:
                return w1, w2, b
        return None

    def test_grid_finds_params_for_and(self) -> None:
        self.assertIsNotNone(self.find_params([0, 0, 0, 1]))

    def test_grid_finds_no_params_for_xor(self) -> None:
        self.assertIsNone(self.find_params([0, 1, 1, 0]))


if __name__ == "__main__":
    unittest.main()
