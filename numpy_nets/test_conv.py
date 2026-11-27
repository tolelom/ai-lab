import unittest

import numpy as np

from numpy_nets.conv import conv2d, conv_layer


class Conv2dTest(unittest.TestCase):
    def test_output_shrinks_by_kernel_size_minus_one(self) -> None:
        out = conv2d(np.zeros((28, 28)), np.zeros((3, 3)))
        self.assertEqual(out.shape, (26, 26))

    def test_each_output_is_sum_of_window_times_kernel(self) -> None:
        image = np.arange(16, dtype=float).reshape(4, 4)
        kernel = np.array([[1.0, 0.0], [0.0, -1.0]])
        expected = np.array(
            [[0 - 5, 1 - 6, 2 - 7], [4 - 9, 5 - 10, 6 - 11],
             [8 - 13, 9 - 14, 10 - 15]],
            dtype=float,
        )
        np.testing.assert_array_equal(conv2d(image, kernel), expected)

    def test_same_kernel_finds_same_pattern_anywhere(self) -> None:
        image = np.zeros((6, 6))
        image[1, 1] = 1.0
        image[4, 3] = 1.0
        out = conv2d(image, np.ones((1, 1)))
        self.assertEqual(out[1, 1], out[4, 3])


class ConvLayerTest(unittest.TestCase):
    def test_shape_is_batch_out_channels_height_width(self) -> None:
        x = np.zeros((5, 3, 10, 10))
        kernels = np.zeros((8, 3, 3, 3))
        out = conv_layer(x, kernels, np.zeros(8))
        self.assertEqual(out.shape, (5, 8, 8, 8))

    def test_each_output_channel_sums_over_all_input_channels(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2, 3, 6, 6))
        kernels = rng.normal(size=(4, 3, 3, 3))
        biases = rng.normal(size=4)
        out = conv_layer(x, kernels, biases)

        n, o = 1, 2
        expected = sum(conv2d(x[n, c], kernels[o, c]) for c in range(3))
        np.testing.assert_allclose(out[n, o], expected + biases[o])

    def test_rejects_channel_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            conv_layer(np.zeros((1, 3, 5, 5)), np.zeros((2, 1, 3, 3)),
                       np.zeros(2))


if __name__ == "__main__":
    unittest.main()
