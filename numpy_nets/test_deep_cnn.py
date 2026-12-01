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
    fold_batchnorm,
    init_deep_cnn,
    load_model,
    parameters,
    save_model,
    train_deep_cnn,
)
from numpy_nets.dense import cross_entropy, one_hot
from numpy_nets.optimizers import SGD, Adam, Momentum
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

    def test_batchnorm_prediction_ignores_batch_mates(self) -> None:
        x, labels = line_images(size=16, seed=0)
        model, _ = train_deep_cnn(
            x, labels, [1, 4, 4], classes=2, optimizer=SGD(0.5),
            epochs=1, batch_size=20, seed=0, batchnorm=True,
        )
        together, _ = deep_forward(x[:10], model)
        alone, _ = deep_forward(x[:1], model)
        np.testing.assert_allclose(alone, together[:1])


class DeepBackwardTest(unittest.TestCase):
    def test_matches_numerical_gradient(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.normal(size=(3, 1, 16, 16))
        targets = one_hot(np.array([0, 2, 1]), 3)
        for batchnorm in (False, True):
            model = init_deep_cnn(
                [1, 2, 3], image_size=16, classes=3, seed=0,
                batchnorm=batchnorm,
            )

            def loss() -> float:
                probs, _ = deep_forward(x, model, training=True)
                return cross_entropy(probs, targets)

            probs, cache = deep_forward(x, model, training=True)
            grads = deep_backward(probs, targets, cache, model)
            pairs = zip(parameters(model), parameters(grads), strict=True)
            for index, (array, grad) in enumerate(pairs):
                with self.subTest(batchnorm=batchnorm, param=index):
                    np.testing.assert_allclose(
                        grad, numeric_grad(loss, array), atol=1e-6
                    )


class TrainDeepCNNTest(unittest.TestCase):
    def test_learns_vertical_versus_horizontal_lines(self) -> None:
        x, labels = line_images(size=16, seed=0)
        runs = [
            (SGD(0.5), False), (Momentum(0.05), False), (Adam(0.01), False),
            (SGD(0.5), True),
        ]
        for optimizer, batchnorm in runs:
            name = type(optimizer).__name__
            with self.subTest(optimizer=name, batchnorm=batchnorm):
                model, _ = train_deep_cnn(
                    x, labels, [1, 4, 4], classes=2, optimizer=optimizer,
                    epochs=5, batch_size=20, seed=0, batchnorm=batchnorm,
                )
                self.assertGreater(deep_accuracy(x, labels, model), 0.95)

    def test_augment_changes_what_the_model_sees(self) -> None:
        x, labels = line_images(size=16, seed=0)

        def blank(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
            return np.zeros_like(images)

        model, _ = train_deep_cnn(
            x, labels, [1, 4, 4], classes=2, optimizer=SGD(0.5),
            epochs=5, batch_size=20, seed=0, augment=blank,
        )
        self.assertLess(deep_accuracy(x, labels, model), 0.7)



class FoldBatchNormTest(unittest.TestCase):
    def test_folded_model_predicts_same_as_original(self) -> None:
        x, labels = line_images(size=16, seed=0)
        model, _ = train_deep_cnn(
            x, labels, [1, 4, 4], classes=2, optimizer=SGD(0.5),
            epochs=2, batch_size=20, seed=0, batchnorm=True,
        )
        folded = fold_batchnorm(model)
        self.assertEqual(folded.norms, ())
        expected, _ = deep_forward(x, model)
        probs, _ = deep_forward(x, folded)
        np.testing.assert_allclose(probs, expected, atol=1e-12)


class SaveLoadTest(unittest.TestCase):
    def test_round_trip_keeps_every_array(self) -> None:
        for batchnorm in (False, True):
            model = init_deep_cnn(
                [1, 4, 6], image_size=16, classes=3, seed=0,
                batchnorm=batchnorm,
            )
            for norm in model.norms:
                norm.running_mean[:] = 0.5
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "nested" / "model.npz"
                save_model(path, model)
                loaded = load_model(path)
            with self.subTest(batchnorm=batchnorm):
                self.assertEqual(len(loaded.convs), 2)
                self.assertEqual(len(loaded.norms), len(model.norms))
                for group, loaded_group in [
                    (model.convs, loaded.convs), (model.norms, loaded.norms)
                ]:
                    for block, loaded_block in zip(group, loaded_group):
                        for array, loaded_array in zip(block, loaded_block):
                            np.testing.assert_array_equal(array, loaded_array)
                np.testing.assert_array_equal(
                    model.dense_weights, loaded.dense_weights
                )
                np.testing.assert_array_equal(
                    model.dense_biases, loaded.dense_biases
                )

if __name__ == "__main__":
    unittest.main()
