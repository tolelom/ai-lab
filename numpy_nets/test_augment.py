import unittest

import numpy as np

from numpy_nets.augment import (
    random_rotate,
    random_shift,
    rotate_images,
    shift_images,
)


def dot_images(count: int) -> np.ndarray:
    images = np.zeros((count, 1, 28, 28))
    images[:, 0, 10, 12] = 1.0
    return images


class ShiftImagesTest(unittest.TestCase):
    def test_moves_content_and_fills_with_zero(self) -> None:
        shifted = shift_images(dot_images(1), dy=2, dx=-3)
        self.assertEqual(shifted[0, 0, 12, 9], 1.0)
        self.assertEqual(shifted.sum(), 1.0)

    def test_content_pushed_off_the_edge_is_dropped(self) -> None:
        shifted = shift_images(dot_images(1), dy=0, dx=20)
        self.assertEqual(shifted.sum(), 0.0)


class RandomShiftTest(unittest.TestCase):
    def test_each_image_moves_within_limit(self) -> None:
        shifted = random_shift(2)(dot_images(200), np.random.default_rng(0))
        rows, cols = np.nonzero(shifted[:, 0])[1:]
        self.assertTrue(np.all(np.abs(rows - 10) <= 2))
        self.assertTrue(np.all(np.abs(cols - 12) <= 2))
        self.assertEqual(len(set(zip(rows - 10, cols - 12))), 25)


class RotateImagesTest(unittest.TestCase):
    def test_zero_degrees_keeps_image(self) -> None:
        images = np.random.default_rng(0).uniform(size=(3, 1, 28, 28))
        np.testing.assert_array_equal(rotate_images(images, 0.0), images)

    def test_ninety_degrees_matches_exact_rotation(self) -> None:
        images = np.random.default_rng(0).uniform(size=(3, 1, 28, 28))
        rotated = rotate_images(images, 90.0)
        np.testing.assert_array_equal(
            rotated, np.rot90(images, k=1, axes=(2, 3))
        )

    def test_random_rotate_keeps_angles_within_limit(self) -> None:
        images = np.zeros((300, 1, 28, 28))
        images[:, 0, 13:15, 14:27] = 1.0
        rotated = random_rotate(20)(images, np.random.default_rng(0))
        rows, cols = np.mgrid[0:28, 0:28]
        x, y = cols - 13.5, 13.5 - rows
        right = rotated[:, 0] * (x > 0)
        ink = right.sum(axis=(1, 2))
        mean_x = (right * x).sum(axis=(1, 2)) / ink
        mean_y = (right * y).sum(axis=(1, 2)) / ink
        tilt = np.degrees(np.arctan2(mean_y, mean_x))
        self.assertLess(np.abs(tilt).max(), 21)
        self.assertGreater(np.abs(tilt).max(), 18)
        self.assertLess(abs(tilt.mean()), 2)


if __name__ == "__main__":
    unittest.main()
