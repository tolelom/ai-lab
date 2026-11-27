import unittest

import numpy as np

from numpy_nets.dense import forward, train
from quantization.int_dense import (
    build_int_model,
    int_forward,
    int_predict,
    requantize,
    sigmoid_table,
)


def blobs(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0]])
    labels = rng.integers(0, 3, size=300)
    x = centers[labels] + rng.normal(scale=0.5, size=(300, 2))
    return x / np.abs(x).max(), labels


class RequantizeTest(unittest.TestCase):
    def test_scales_rounds_and_clips_to_int8(self) -> None:
        acc = np.array([100, -100, 10_000, -10_000], dtype=np.int32)
        out = requantize(acc, multiplier=0.5)
        self.assertEqual(out.dtype, np.int8)
        np.testing.assert_array_equal(out, [50, -50, 127, -127])


class SigmoidTableTest(unittest.TestCase):
    def test_maps_int8_input_to_int8_sigmoid(self) -> None:
        table = sigmoid_table(z_scale=8 / 127)
        self.assertEqual(table.dtype, np.int8)
        self.assertEqual(len(table), 255)
        self.assertEqual(table[127], 64)
        self.assertEqual(table[0], 0)
        self.assertEqual(table[254], 127)


class IntModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.x, self.labels = blobs(seed=0)
        self.params, _ = train(
            self.x, self.labels, [2, 8, 3], learning_rate=0.5,
            epochs=20, batch_size=30, seed=0,
        )
        self.model = build_int_model(self.params, self.x[:100])

    def test_matmuls_see_only_integers(self) -> None:
        trace = int_forward(self.model, self.x[:5])
        for step in trace:
            with self.subTest(step=step.name):
                self.assertEqual(step.inputs.dtype, np.int8)
                self.assertEqual(step.weights.dtype, np.int8)
                self.assertEqual(step.accumulator.dtype, np.int32)

    def test_agrees_with_float_model(self) -> None:
        float_pred = forward(self.x, self.params)[-1].argmax(axis=1)
        int_pred = int_predict(self.model, self.x)
        self.assertGreater((float_pred == int_pred).mean(), 0.97)


if __name__ == "__main__":
    unittest.main()
