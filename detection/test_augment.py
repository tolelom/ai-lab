import unittest

import numpy as np

from detection.augment import random_scene_shift, shift_scene
from detection.scenes import CANVAS, make_scene
from detection.test_scenes import fake_digits


def ink_outside_boxes(image: np.ndarray, boxes: np.ndarray) -> float:
    outside = np.ones_like(image, dtype=bool)
    for x1, y1, x2, y2 in boxes.astype(int):
        outside[y1:y2, x1:x2] = False
    return float(image[outside].sum())


class ShiftSceneTest(unittest.TestCase):
    def test_image_and_boxes_move_together(self) -> None:
        image = np.zeros((CANVAS, CANVAS))
        image[10:20, 30:36] = 1.0
        boxes = np.array([[30.0, 10.0, 36.0, 20.0]])
        moved, moved_boxes = shift_scene(image, boxes, dy=5, dx=-7)
        np.testing.assert_array_equal(moved_boxes, [[23.0, 15.0, 29.0, 25.0]])
        self.assertEqual(moved[15:25, 23:29].sum(), 60.0)
        self.assertEqual(moved.sum(), 60.0)


class RandomSceneShiftTest(unittest.TestCase):
    def test_shifted_scenes_keep_every_object_whole(self) -> None:
        digits, labels = fake_digits()
        augment = random_scene_shift(max_shift=16)
        rng = np.random.default_rng(0)
        moved_any = False
        for seed in range(50):
            scene = make_scene(digits, labels, np.random.default_rng(seed))
            image, boxes, classes = augment(scene, rng)
            with self.subTest(seed=seed):
                self.assertTrue(np.all(boxes[:, :2] >= 0))
                self.assertTrue(np.all(boxes[:, 2:] <= CANVAS))
                self.assertEqual(ink_outside_boxes(image, boxes), 0.0)
                self.assertAlmostEqual(image.sum(), scene[0].sum())
                np.testing.assert_array_equal(classes, scene[2])
            moved_any |= not np.array_equal(boxes, scene[1])
        self.assertTrue(moved_any)


if __name__ == "__main__":
    unittest.main()
