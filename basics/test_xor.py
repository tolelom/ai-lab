import unittest

from basics.network import Layer, forward, sigmoid
from basics.test_network import INPUTS, XOR
from basics.xor import (
    XOR_SIZES,
    layers_from_params,
    params_from_layers,
    random_params,
    train_xor,
    xor_loss,
)


class LayersFromParamsTest(unittest.TestCase):
    def test_slices_flat_params_into_layers_in_order(self) -> None:
        params = [float(v) for v in range(9)]
        layers = layers_from_params(params, [2, 2, 1])
        self.assertEqual(
            layers,
            [
                Layer(weights=[[0, 1], [2, 3]], biases=[4, 5]),
                Layer(weights=[[6, 7]], biases=[8]),
            ],
        )

    def test_rejects_wrong_param_count(self) -> None:
        with self.assertRaises(ValueError):
            layers_from_params([0.0] * 8, [2, 2, 1])


class ParamsFromLayersTest(unittest.TestCase):
    def test_round_trips_with_layers_from_params(self) -> None:
        params = random_params(9, seed=0)
        layers = layers_from_params(params, XOR_SIZES)
        self.assertEqual(params_from_layers(layers), params)


class RandomParamsTest(unittest.TestCase):
    def test_same_seed_gives_same_params(self) -> None:
        self.assertEqual(random_params(9, seed=0), random_params(9, seed=0))

    def test_values_lie_between_minus_one_and_one(self) -> None:
        self.assertTrue(all(-1 <= v <= 1 for v in random_params(9, seed=0)))


class TrainXorTest(unittest.TestCase):
    def test_training_lowers_loss_and_learns_xor(self) -> None:
        init = random_params(9, seed=0)
        trained = train_xor(init, learning_rate=2.0, steps=3000)
        self.assert_learned_xor(init, trained)

    def test_backprop_training_learns_xor(self) -> None:
        init = random_params(9, seed=0)
        trained = train_xor(
            init, learning_rate=2.0, steps=3000, use_backprop=True
        )
        self.assert_learned_xor(init, trained)

    def assert_learned_xor(
        self, init: list[float], trained: list[float]
    ) -> None:
        self.assertLess(xor_loss(trained), xor_loss(init) / 100)
        layers = layers_from_params(trained, XOR_SIZES)
        for (x1, x2), want in zip(INPUTS, XOR):
            with self.subTest(x1=x1, x2=x2):
                (y,) = forward([x1, x2], layers, sigmoid)
                self.assertEqual(round(y), want)


if __name__ == "__main__":
    unittest.main()
