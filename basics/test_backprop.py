import unittest

from basics.backprop import network_gradient, neuron_gradient
from basics.gradient import numerical_gradient
from basics.network import sigmoid
from basics.xor import (
    XOR_SIZES,
    layers_from_params,
    params_from_layers,
    random_params,
    xor_gradient,
    xor_loss,
)


def neuron_loss(
    params: list[float], inputs: list[float], target: float
) -> float:
    *weights, bias = params
    z = sum(w * x for w, x in zip(weights, inputs)) + bias
    return (sigmoid(z) - target) ** 2


class NeuronGradientTest(unittest.TestCase):
    def test_matches_numerical_gradient(self) -> None:
        inputs, weights, bias, target = [1.0, 0.5], [0.3, -0.8], 0.1, 1.0
        dweights, dbias = neuron_gradient(inputs, weights, bias, target)

        numeric = numerical_gradient(
            lambda p: neuron_loss(p, inputs, target), weights + [bias]
        )
        for analytic, approx in zip(dweights + [dbias], numeric):
            self.assertAlmostEqual(analytic, approx, places=7)

    def test_zero_input_gets_zero_weight_gradient(self) -> None:
        dweights, _ = neuron_gradient([0.0, 1.0], [0.3, -0.8], 0.1, 1.0)
        self.assertEqual(dweights[0], 0)



class NetworkGradientTest(unittest.TestCase):
    def test_single_layer_matches_neuron_gradient(self) -> None:
        layers = layers_from_params([0.3, -0.8, 0.1], [2, 1])
        (grad,) = network_gradient([1.0, 0.5], [1.0], layers)
        dweights, dbias = neuron_gradient([1.0, 0.5], [0.3, -0.8], 0.1, 1.0)
        self.assertEqual(params_from_layers([grad]), dweights + [dbias])

    def test_xor_gradient_matches_numerical_gradient(self) -> None:
        for seed in range(3):
            params = random_params(9, seed)
            numeric = numerical_gradient(xor_loss, params)
            for analytic, approx in zip(xor_gradient(params), numeric):
                with self.subTest(seed=seed):
                    self.assertAlmostEqual(analytic, approx, places=7)

    def test_wider_network_matches_numerical_gradient(self) -> None:
        sizes = [2, 4, 3, 1]
        params = random_params(31, seed=0)
        numeric = numerical_gradient(lambda p: xor_loss(p, sizes), params)
        for analytic, approx in zip(xor_gradient(params, sizes), numeric):
            self.assertAlmostEqual(analytic, approx, places=7)

if __name__ == "__main__":
    unittest.main()
