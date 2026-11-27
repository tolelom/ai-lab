import unittest

from basics.network import Layer, forward, layer_forward, sigmoid, step

INPUTS = [(0, 0), (0, 1), (1, 0), (1, 1)]
XOR = [0, 1, 1, 0]


def xor_network(scale: float) -> list[Layer]:
    hidden = Layer(
        weights=[[-scale, -scale], [scale, scale]],
        biases=[1.5 * scale, -0.5 * scale],
    )
    output = Layer(weights=[[scale, scale]], biases=[-1.5 * scale])
    return [hidden, output]


class ActivationTest(unittest.TestCase):
    def test_step_is_one_only_above_zero(self) -> None:
        self.assertEqual([step(z) for z in (-1, 0, 1)], [0, 0, 1])

    def test_sigmoid_is_half_at_zero(self) -> None:
        self.assertEqual(sigmoid(0), 0.5)

    def test_sigmoid_approaches_zero_and_one(self) -> None:
        self.assertLess(sigmoid(-10), 0.001)
        self.assertGreater(sigmoid(10), 0.999)


class LayerForwardTest(unittest.TestCase):
    def test_each_neuron_gets_its_own_weighted_sum(self) -> None:
        layer = Layer(weights=[[1, 2], [3, 4]], biases=[0.5, -1])
        outputs = layer_forward([1, 1], layer, activation=lambda z: z)
        self.assertEqual(outputs, [3.5, 6])


class ForwardTest(unittest.TestCase):
    def test_step_network_computes_xor(self) -> None:
        layers = xor_network(scale=1)
        for (x1, x2), want in zip(INPUTS, XOR):
            with self.subTest(x1=x1, x2=x2):
                self.assertEqual(forward([x1, x2], layers, step), [want])

    def test_sigmoid_network_approximates_xor(self) -> None:
        layers = xor_network(scale=10)
        for (x1, x2), want in zip(INPUTS, XOR):
            with self.subTest(x1=x1, x2=x2):
                (y,) = forward([x1, x2], layers, sigmoid)
                self.assertAlmostEqual(y, want, delta=0.01)


if __name__ == "__main__":
    unittest.main()
