import unittest

import numpy as np

from numpy_nets.cnn import cnn_forward, train_cnn
from quantization.int_cnn import (
    build_int_cnn,
    int_cnn_forward,
    int_cnn_predict,
)


def line_images(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, size=200)
    x = rng.uniform(0, 0.1, size=(200, 1, 8, 8))
    positions = rng.integers(1, 7, size=200)
    for i, (label, pos) in enumerate(zip(labels, positions)):
        if label == 0:
            x[i, 0, :, pos] += 0.9
        else:
            x[i, 0, pos, :] += 0.9
    return x, labels


class IntCNNTest(unittest.TestCase):
    def setUp(self) -> None:
        self.x, self.labels = line_images(seed=0)
        self.params, _ = train_cnn(
            self.x, self.labels, channels=4, classes=2,
            learning_rate=0.5, epochs=5, batch_size=20, seed=0,
        )

    def test_matmuls_see_only_integers(self) -> None:
        for per_channel in (False, True):
            model = build_int_cnn(self.params, self.x[:50], per_channel)
            for step in int_cnn_forward(model, self.x[:3]):
                with self.subTest(per_channel=per_channel, step=step.name):
                    self.assertEqual(step.inputs.dtype, np.int8)
                    self.assertEqual(step.weights.dtype, np.int8)
                    self.assertEqual(step.accumulator.dtype, np.int32)

    def test_agrees_with_float_model(self) -> None:
        float_pred = cnn_forward(self.x, self.params)[0].argmax(axis=1)
        for per_channel in (False, True):
            model = build_int_cnn(self.params, self.x[:50], per_channel)
            agreement = (int_cnn_predict(model, self.x) == float_pred).mean()
            with self.subTest(per_channel=per_channel):
                self.assertGreater(agreement, 0.97)


if __name__ == "__main__":
    unittest.main()
