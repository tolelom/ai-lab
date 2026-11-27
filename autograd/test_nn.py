import unittest

from autograd.nn import MLP, train_xor_autograd, xor_loss_value
from basics.gradient import descend
from basics.xor import XOR_SIZES, random_params, xor_gradient, xor_loss


class MLPTest(unittest.TestCase):
    def test_parameters_keep_flat_order(self) -> None:
        params = random_params(9, seed=0)
        mlp = MLP(XOR_SIZES, params)
        self.assertEqual([p.data for p in mlp.parameters()], params)

    def test_loss_matches_list_version(self) -> None:
        params = random_params(9, seed=1)
        loss = xor_loss_value(MLP(XOR_SIZES, params))
        self.assertAlmostEqual(loss.data, xor_loss(params))

    def test_backward_matches_hand_written_backprop(self) -> None:
        for seed in range(3):
            params = random_params(9, seed)
            mlp = MLP(XOR_SIZES, params)
            xor_loss_value(mlp).backward()
            for auto, hand in zip(mlp.parameters(), xor_gradient(params)):
                with self.subTest(seed=seed):
                    self.assertAlmostEqual(auto.grad, hand, places=12)


class TrainXorAutogradTest(unittest.TestCase):
    def test_follows_same_path_as_hand_written_backprop(self) -> None:
        init = random_params(9, seed=0)
        auto = train_xor_autograd(init, learning_rate=2.0, steps=200)
        hand = descend(xor_gradient, init, learning_rate=2.0, steps=200)
        for a, h in zip(auto, hand):
            self.assertAlmostEqual(a, h, places=9)


if __name__ == "__main__":
    unittest.main()
