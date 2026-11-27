import unittest

import numpy as np

from numpy_nets.moe import (
    balance_loss,
    init_moe,
    moe_accuracy,
    moe_backward,
    moe_forward,
    moe_loss,
    train_moe,
)
from numpy_nets.dense import one_hot
from numpy_nets.test_cnn import numeric_grad


class ForwardTest(unittest.TestCase):
    def test_output_is_gate_times_chosen_expert(self) -> None:
        rng = np.random.default_rng(0)
        model = init_moe(4, 3, 5, 2, seed=0)
        x = rng.normal(size=(6, 4))
        _, cache = moe_forward(x, model)

        for n in range(len(x)):
            e = cache.chosen[n]
            expert = model.experts[e]
            hidden = np.maximum(x[n] @ expert.w1 + expert.b1, 0)
            expected = cache.gates[n] * (hidden @ expert.w2 + expert.b2)
            np.testing.assert_allclose(cache.logits[n], expected)


class BalanceLossTest(unittest.TestCase):
    def test_is_one_when_routing_is_perfectly_even(self) -> None:
        probs = np.full((4, 4), 0.25)
        chosen = np.array([0, 1, 2, 3])
        self.assertAlmostEqual(balance_loss(probs, chosen, 4), 1.0)

    def test_equals_expert_count_when_one_expert_takes_all(self) -> None:
        probs = np.tile([1.0, 0.0, 0.0], (5, 1))
        chosen = np.zeros(5, dtype=int)
        self.assertAlmostEqual(balance_loss(probs, chosen, 3), 3.0)


class BackwardTest(unittest.TestCase):
    def test_matches_numerical_gradient(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=(8, 4))
        targets = one_hot(rng.integers(0, 2, size=8), 2)
        model = init_moe(4, 3, 3, 2, seed=1)

        for weight in (0.0, 0.5):
            def loss() -> float:
                return moe_loss(x, targets, model, weight)

            probs, cache = moe_forward(x, model)
            grads = moe_backward(probs, targets, cache, model, weight)
            pairs = [(model.router_w, grads.router_w),
                     (model.router_b, grads.router_b)]
            for expert, gexpert in zip(model.experts, grads.experts):
                pairs += list(zip(expert, gexpert))
            for index, (array, grad) in enumerate(pairs):
                with self.subTest(weight=weight, param=index):
                    np.testing.assert_allclose(
                        grad, numeric_grad(loss, array), atol=1e-6
                    )


class TrainTest(unittest.TestCase):
    def test_learns_separable_blobs(self) -> None:
        rng = np.random.default_rng(0)
        centers = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0]])
        labels = rng.integers(0, 3, size=300)
        x = centers[labels] + rng.normal(scale=0.5, size=(300, 2))

        model, _ = train_moe(
            x, labels, experts=3, hidden=8, classes=3, learning_rate=0.1,
            epochs=20, batch_size=30, balance_weight=0.01, seed=0,
        )
        self.assertGreater(moe_accuracy(x, labels, model), 0.95)


if __name__ == "__main__":
    unittest.main()
