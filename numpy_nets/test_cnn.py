import unittest
from collections.abc import Callable

import numpy as np

from numpy_nets.cnn import (
    CNNParams,
    cnn_accuracy,
    cnn_backward,
    cnn_forward,
    conv_backward,
    conv_forward,
    init_cnn,
    maxpool_backward,
    maxpool_forward,
    train_cnn,
)
from numpy_nets.conv import conv_layer
from numpy_nets.dense import cross_entropy, one_hot


def numeric_grad(f: Callable[[], float], array: np.ndarray) -> np.ndarray:
    grad = np.zeros_like(array)
    h = 1e-5
    for index in np.ndindex(array.shape):
        original = array[index]
        array[index] = original + h
        plus = f()
        array[index] = original - h
        minus = f()
        array[index] = original
        grad[index] = (plus - minus) / (2 * h)
    return grad


class ConvForwardTest(unittest.TestCase):
    def test_matches_loop_version(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2, 3, 7, 6))
        kernels = rng.normal(size=(4, 3, 3, 2))
        biases = rng.normal(size=4)
        out, _ = conv_forward(x, kernels, biases)
        np.testing.assert_allclose(out, conv_layer(x, kernels, biases))


class ConvBackwardTest(unittest.TestCase):
    def test_matches_numerical_gradient(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2, 2, 5, 5))
        kernels = rng.normal(size=(3, 2, 3, 3))
        biases = rng.normal(size=3)
        weight = rng.normal(size=(2, 3, 3, 3))

        def loss() -> float:
            out, _ = conv_forward(x, kernels, biases)
            return float(np.sum(out * weight))

        _, cache = conv_forward(x, kernels, biases)
        dx, dkernels, dbiases = conv_backward(weight, cache)
        np.testing.assert_allclose(dx, numeric_grad(loss, x), atol=1e-6)
        np.testing.assert_allclose(
            dkernels, numeric_grad(loss, kernels), atol=1e-6
        )
        np.testing.assert_allclose(
            dbiases, numeric_grad(loss, biases), atol=1e-6
        )


class MaxPoolTest(unittest.TestCase):
    def test_keeps_largest_value_of_each_two_by_two_block(self) -> None:
        x = np.array([[[[1, 2, 0, 0], [3, 4, 0, 5],
                        [0, 0, 1, 1], [9, 0, 1, 2]]]], dtype=float)
        out, _ = maxpool_forward(x)
        np.testing.assert_array_equal(out, [[[[4, 5], [9, 2]]]])

    def test_odd_size_drops_last_row_and_column(self) -> None:
        out, _ = maxpool_forward(np.zeros((1, 1, 5, 5)))
        self.assertEqual(out.shape, (1, 1, 2, 2))

    def test_gradient_goes_only_to_the_winner(self) -> None:
        x = np.array([[[[1, 2], [3, 4]]]], dtype=float)
        _, cache = maxpool_forward(x)
        dx = maxpool_backward(np.array([[[[10.0]]]]), cache)
        np.testing.assert_array_equal(dx, [[[[0, 0], [0, 10]]]])

    def test_matches_numerical_gradient(self) -> None:
        rng = np.random.default_rng(2)
        x = rng.normal(size=(2, 3, 5, 5))
        weight = rng.normal(size=(2, 3, 2, 2))

        def loss() -> float:
            out, _ = maxpool_forward(x)
            return float(np.sum(out * weight))

        _, cache = maxpool_forward(x)
        dx = maxpool_backward(weight, cache)
        np.testing.assert_allclose(dx, numeric_grad(loss, x), atol=1e-6)


class CNNTest(unittest.TestCase):
    def test_full_model_gradient_matches_numerical(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.normal(size=(3, 1, 8, 8))
        targets = one_hot(np.array([0, 2, 1]), 3)
        params = init_cnn(channels=2, image_size=8, classes=3, seed=0)

        def loss() -> float:
            probs, _ = cnn_forward(x, params)
            return cross_entropy(probs, targets)

        probs, cache = cnn_forward(x, params)
        grads = cnn_backward(probs, targets, cache, params)
        for name, array, grad in zip(CNNParams._fields, params, grads):
            with self.subTest(param=name):
                np.testing.assert_allclose(
                    grad, numeric_grad(loss, array), atol=1e-6
                )

    def test_learns_vertical_versus_horizontal_lines(self) -> None:
        rng = np.random.default_rng(4)
        labels = rng.integers(0, 2, size=200)
        x = rng.normal(scale=0.1, size=(200, 1, 8, 8))
        positions = rng.integers(1, 7, size=200)
        for i, (label, pos) in enumerate(zip(labels, positions)):
            if label == 0:
                x[i, 0, :, pos] += 1.0
            else:
                x[i, 0, pos, :] += 1.0

        params, _ = train_cnn(
            x, labels, channels=4, classes=2, learning_rate=0.5,
            epochs=5, batch_size=20, seed=0,
        )
        self.assertGreater(cnn_accuracy(x, labels, params), 0.95)


if __name__ == "__main__":
    unittest.main()
