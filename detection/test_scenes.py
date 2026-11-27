import unittest

import numpy as np

from detection.boxes import iou_matrix
from detection.scenes import make_scene, resize_nearest, tight_crop


def fake_digits() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    images = np.zeros((20, 28, 28))
    for image in images:
        top, left = rng.integers(2, 8, size=2)
        image[top:top + 18, left:left + 14] = rng.uniform(0.3, 1.0)
    return images, np.arange(20) % 10


class CropResizeTest(unittest.TestCase):
    def test_tight_crop_removes_empty_border(self) -> None:
        image = np.zeros((28, 28))
        image[5:12, 8:20] = 1.0
        self.assertEqual(tight_crop(image).shape, (7, 12))

    def test_resize_nearest_gives_requested_shape(self) -> None:
        out = resize_nearest(np.ones((7, 12)), 14, 24)
        self.assertEqual(out.shape, (14, 24))


class MakeSceneTest(unittest.TestCase):
    def setUp(self) -> None:
        self.digits, self.labels = fake_digits()

    def test_boxes_fit_canvas_and_do_not_overlap(self) -> None:
        for seed in range(30):
            image, boxes, classes = make_scene(
                self.digits, self.labels, np.random.default_rng(seed)
            )
            with self.subTest(seed=seed):
                self.assertEqual(image.shape, (64, 64))
                self.assertTrue(1 <= len(boxes) <= 3)
                self.assertEqual(len(boxes), len(classes))
                self.assertTrue(np.all(boxes[:, :2] >= 0))
                self.assertTrue(np.all(boxes[:, 2:] <= 64))
                overlaps = iou_matrix(boxes, boxes) - np.eye(len(boxes))
                self.assertTrue(np.all(overlaps == 0))

    def test_ink_lies_only_inside_boxes(self) -> None:
        image, boxes, _ = make_scene(
            self.digits, self.labels, np.random.default_rng(3)
        )
        outside = np.ones_like(image, dtype=bool)
        for x1, y1, x2, y2 in boxes.astype(int):
            outside[y1:y2, x1:x2] = False
            self.assertGreater(image[y1:y2, x1:x2].max(), 0)
        self.assertEqual(image[outside].max(), 0)

    def test_same_seed_gives_same_scene(self) -> None:
        a = make_scene(self.digits, self.labels, np.random.default_rng(5))
        b = make_scene(self.digits, self.labels, np.random.default_rng(5))
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left, right)


if __name__ == "__main__":
    unittest.main()
