import tempfile
import unittest
from pathlib import Path

import numpy as np

from numpy_nets.cnn import cnn_forward, init_cnn
from numpy_nets.deep_cnn import (
    ConvParams,
    DeepCNN,
    deep_accuracy,
    deep_backward,
    deep_forward,
    init_deep_cnn,
    load_model,
    save_model,
    train_deep_cnn,
)
from numpy_nets.dense import cross_entropy, one_hot
from numpy_nets.test_cnn import numeric_grad


def line_images(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=200)
    x = rng.uniform(0, 0.1, size=(200, 1, size, size))
    positions = rng.integers(2, size - 2, size=200)
    for i, (label, pos) in enumerate(zip(labels, positions)):
        if label == 0:
            x[i, 0, :, pos] += 0.9
        else:
            x[i, 0, pos, :] += 0.9
    return x, labels


class DeepForwardTest(unittest.TestCase):
    def test_one_block_matches_single_layer_cnn(self) -> None:
        single = init_cnn(channels=3, image_size=8, classes=2, seed=0)
        deep = DeepCNN(
            [ConvParams(single.kernels, single.conv_biases)],
            single.dense_weights,
            single.dense_biases,
        )
        x = np.random.default_rng(0).normal(size=(4, 1, 8, 8))
        expected, _ = cnn_forward(x, single)
        probs, _ = deep_forward(x, deep)
        np.testing.assert_allclose(probs, expected)

    def test_shapes_shrink_through_blocks(self) -> None:
        model = init_deep_cnn([1, 4, 6], image_size=16, classes=3, seed=0)
        self.assertEqual(model.dense_weights.shape, (6 * 2 * 2, 3))


class DeepBackwardTest(unittest.TestCase):
    def test_matches_numerical_gradient(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=(3, 1, 16, 16))
        targets = one_hot(np.array([0, 2, 1]), 3)
        model = init_deep_cnn([1, 2, 3], image_size=16, classes=3, seed=0)

        def loss() -> float:
            probs, _ = deep_forward(x, model)
            return cross_entropy(probs, targets)

        probs, cache = deep_forward(x, model)
        grads = deep_backward(probs, targets, cache, model)
        pairs = [
            (array, grad)
            for block, gblock in zip(model.convs, grads.convs)
            for array, grad in zip(block, gblock)
        ]
        pairs += [
            (model.dense_weights, grads.dense_weights),
            (model.dense_biases, grads.dense_biases),
        ]
        for index, (array, grad) in enumerate(pairs):
            with self.subTest(param=index):
                np.testing.assert_allclose(
                    grad, numeric_grad(loss, array), atol=1e-6
                )


class TrainDeepCNNTest(unittest.TestCase):
    def test_learns_vertical_versus_horizontal_lines(self) -> None:
        x, labels = line_images(size=16, seed=0)
        model, _ = train_deep_cnn(
            x, labels, [1, 4, 4], classes=2, learning_rate=0.5,
            epochs=5, batch_size=20, seed=0,
        )
        self.assertGreater(deep_accuracy(x, labels, model), 0.95)



class SaveLoadTest(unittest.TestCase):
    def test_round_trip_keeps_every_array(self) -> None:
        model = init_deep_cnn([1, 4, 6], image_size=16, classes=3, seed=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "model.npz"
            save_model(path, model)
            loaded = load_model(path)
        self.assertEqual(len(loaded.convs), 2)
        for block, loaded_block in zip(model.convs, loaded.convs):
            for array, loaded_array in zip(block, loaded_block):
                np.testing.assert_array_equal(array, loaded_array)
        np.testing.assert_array_equal(
            model.dense_weights, loaded.dense_weights
        )
        np.testing.assert_array_equal(model.dense_biases, loaded.dense_biases)

if __name__ == "__main__":
    unittest.main()
