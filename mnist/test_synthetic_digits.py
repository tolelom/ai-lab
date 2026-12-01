import unittest

import numpy as np

from mnist.synthetic_digits import (
    FILLED,
    PLAIN,
    RANDOMIZED,
    render_digit,
    synthetic_batch,
)


class RenderDigitTest(unittest.TestCase):
    def test_every_digit_has_its_own_shape(self) -> None:
        images = [
            render_digit(d, PLAIN, np.random.default_rng(0)) for d in range(10)
        ]
        for image in images:
            self.assertEqual(image.shape, (28, 28))
            self.assertGreaterEqual(image.min(), 0.0)
            self.assertLessEqual(image.max(), 1.0)
            self.assertGreater(image.sum(), 20)
        for a in range(10):
            for b in range(a + 1, 10):
                with self.subTest(a=a, b=b):
                    diff = np.abs(images[a] - images[b]).sum()
                    self.assertGreater(diff, 20)

    def test_plain_style_never_varies(self) -> None:
        first = render_digit(3, PLAIN, np.random.default_rng(0))
        second = render_digit(3, PLAIN, np.random.default_rng(1))
        np.testing.assert_array_equal(first, second)

    def test_randomized_style_varies_but_keeps_a_margin(self) -> None:
        rng = np.random.default_rng(0)
        images = [render_digit(5, RANDOMIZED, rng) for _ in range(50)]
        self.assertGreater(np.abs(images[0] - images[1]).sum(), 5)
        for image in images:
            ink = image > 0.05
            self.assertFalse(ink[:2].any() or ink[-2:].any())
            self.assertFalse(ink[:, :2].any() or ink[:, -2:].any())

    def test_filled_style_reaches_the_border(self) -> None:
        image = render_digit(1, FILLED, np.random.default_rng(0))
        rows = np.flatnonzero((image > 0.05).any(axis=1))
        self.assertLessEqual(rows[0], 1)
        self.assertGreaterEqual(rows[-1], 26)


class SyntheticBatchTest(unittest.TestCase):
    def test_labels_are_balanced_and_images_batched(self) -> None:
        images, labels = synthetic_batch(200, RANDOMIZED, seed=0)
        self.assertEqual(images.shape, (200, 1, 28, 28))
        np.testing.assert_array_equal(np.bincount(labels), [20] * 10)


if __name__ == "__main__":
    unittest.main()
