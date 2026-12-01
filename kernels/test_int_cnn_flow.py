import unittest

import numpy as np

from kernels.native import unsigned_matmul
from numpy_nets.deep_cnn import train_deep_cnn
from numpy_nets.optimizers import SGD
from numpy_nets.test_deep_cnn import line_images
from quantization.int_deep_cnn import build_int_deep_cnn, int_deep_forward


class NativeIntCNNTest(unittest.TestCase):
    def test_vnni_path_gives_identical_accumulators(self) -> None:
        x, labels = line_images(size=16, seed=0)
        model, _ = train_deep_cnn(
            x, labels, [1, 4, 4], classes=2, optimizer=SGD(0.5),
            epochs=2, batch_size=20, seed=0,
        )
        int_model = build_int_deep_cnn(model, x[:50], per_channel=True)
        numpy_steps, _ = int_deep_forward(int_model, x)
        native_steps, _ = int_deep_forward(
            int_model, x, matmul=unsigned_matmul
        )
        for ours, theirs in zip(numpy_steps, native_steps, strict=True):
            with self.subTest(step=ours.name):
                np.testing.assert_array_equal(
                    theirs.accumulator, ours.accumulator
                )


if __name__ == "__main__":
    unittest.main()
