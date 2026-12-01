from collections.abc import Callable

import numpy as np

from detection.scenes import CANVAS, Scene
from numpy_nets.augment import shift_images

SceneAugment = Callable[[Scene, np.random.Generator], Scene]


def shift_scene(
    image: np.ndarray, boxes: np.ndarray, dy: int, dx: int
) -> tuple[np.ndarray, np.ndarray]:
    moved = shift_images(image, dy, dx)
    return moved, boxes + np.array([dx, dy, dx, dy], dtype=float)


def random_scene_shift(max_shift: int) -> SceneAugment:
    def augment(scene: Scene, rng: np.random.Generator) -> Scene:
        image, boxes, classes = scene
        low = np.maximum(-boxes[:, :2].min(axis=0), -max_shift)
        high = np.minimum(CANVAS - boxes[:, 2:].max(axis=0), max_shift)
        dx, dy = (int(rng.integers(lo, hi + 1)) for lo, hi in zip(low, high))
        moved, moved_boxes = shift_scene(image, boxes, dy, dx)
        return moved, moved_boxes, classes

    return augment
