import unittest

import numpy as np

from basics.gradient import numerical_gradient
from basics.network import Layer, layer_forward, sigmoid
from numpy_nets.dense import (
    DenseParams,
    accuracy,
    backward,
    cross_entropy,
    forward,
    init_params,
    one_hot,
    softmax,
    train,
)


def flatten(params: list[DenseParams]) -> list[float]:
    return [float(v) for w, b in params for v in [*w.ravel(), *b]]


def unflatten(flat: list[float], like: list[DenseParams]) -> list[DenseParams]:
    out, start = [], 0
    for w, b in like:
        w_new = np.array(flat[start:start + w.size]).reshape(w.shape)
        start += w.size
        b_new = np.array(flat[start:start + b.size])
        start += b.size
        out.append(DenseParams(w_new, b_new))
    return out


class VectorizedLayerTest(unittest.TestCase):
    def test_matches_list_version(self) -> None:
        rows = [[0.2, -0.5, 0.9], [1.0, 0.3, -0.7]]
        biases = [0.1, -0.2]
        inputs = [0.5, -1.0, 2.0]
        expected = layer_forward(inputs, Layer(rows, biases), sigmoid)

        params = [DenseParams(np.array(rows).T, np.array(biases))]
        hidden_only = forward(np.array([inputs]), params, output="sigmoid")
        np.testing.assert_allclose(hidden_only[-1][0], expected)


class SoftmaxTest(unittest.TestCase):
    def test_rows_sum_to_one(self) -> None:
        probs = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
        np.testing.assert_allclose(probs.sum(axis=1), [1.0, 1.0])
        np.testing.assert_allclose(probs[1], [1 / 3] * 3)

    def test_large_inputs_do_not_overflow(self) -> None:
        probs = softmax(np.array([[1000.0, 1001.0]]))
        self.assertFalse(np.isnan(probs).any())


class CrossEntropyTest(unittest.TestCase):
    def test_uniform_guess_costs_log_of_class_count(self) -> None:
        probs = np.full((2, 10), 0.1)
        targets = one_hot(np.array([3, 7]), 10)
        self.assertAlmostEqual(cross_entropy(probs, targets), np.log(10))

    def test_confident_correct_guess_costs_almost_nothing(self) -> None:
        probs = np.array([[0.999, 0.001]])
        targets = one_hot(np.array([0]), 2)
        self.assertLess(cross_entropy(probs, targets), 0.01)


class BackwardTest(unittest.TestCase):
    def test_matches_numerical_gradient(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(size=(5, 3))
        targets = one_hot(rng.integers(0, 2, size=5), 2)
        params = init_params([3, 4, 2], seed=0)

        def loss(flat: list[float]) -> float:
            p = unflatten(flat, params)
            return cross_entropy(forward(x, p)[-1], targets)

        grads = backward(params, forward(x, params), targets)
        numeric = numerical_gradient(loss, flatten(params))
        np.testing.assert_allclose(flatten(grads), numeric, atol=1e-7)


class TrainTest(unittest.TestCase):
    def test_learns_separable_blobs(self) -> None:
        rng = np.random.default_rng(0)
        centers = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0]])
        labels = rng.integers(0, 3, size=300)
        x = centers[labels] + rng.normal(scale=0.5, size=(300, 2))

        params, _ = train(
            x, labels, [2, 8, 3], learning_rate=0.5,
            epochs=20, batch_size=30, seed=0,
        )
        self.assertGreater(accuracy(x, labels, params), 0.95)


if __name__ == "__main__":
    unittest.main()
