import unittest

import numpy as np

from numpy_nets.deep_cnn import deep_forward, train_deep_cnn
from quantization.int_deep_cnn import (
    block_errors,
    build_int_deep_cnn,
    int_deep_forward,
    int_deep_predict,
)
from numpy_nets.test_deep_cnn import line_images


class IntDeepCNNTest(unittest.TestCase):
    def setUp(self) -> None:
        self.x, self.labels = line_images(size=16, seed=0)
        self.model, _ = train_deep_cnn(
            self.x, self.labels, [1, 4, 4], classes=2, learning_rate=0.5,
            epochs=5, batch_size=20, seed=0,
        )

    def test_matmuls_see_only_integers(self) -> None:
        int_model = build_int_deep_cnn(self.model, self.x[:50], True)
        steps, _ = int_deep_forward(int_model, self.x[:3])
        self.assertEqual(len(steps), 3)
        for step in steps:
            with self.subTest(step=step.name):
                self.assertEqual(step.inputs.dtype, np.int8)
                self.assertEqual(step.weights.dtype, np.int8)
                self.assertEqual(step.accumulator.dtype, np.int32)

    def test_agrees_with_float_model(self) -> None:
        float_pred = deep_forward(self.x, self.model)[0].argmax(axis=1)
        for per_channel in (False, True):
            int_model = build_int_deep_cnn(
                self.model, self.x[:50], per_channel
            )
            agreement = (int_deep_predict(int_model, self.x) == float_pred)
            with self.subTest(per_channel=per_channel):
                self.assertGreater(agreement.mean(), 0.97)

    def test_block_errors_are_small_and_one_per_block(self) -> None:
        int_model = build_int_deep_cnn(self.model, self.x[:50], True)
        errors = block_errors(self.model, int_model, self.x)
        self.assertEqual(len(errors), 2)
        self.assertTrue(all(0 <= e < 0.1 for e in errors))


if __name__ == "__main__":
    unittest.main()
