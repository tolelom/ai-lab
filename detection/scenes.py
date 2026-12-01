import numpy as np

from detection.boxes import iou_matrix

CANVAS = 64
MAX_OBJECTS = 3
MIN_SIDE = 12
MAX_SIDE = 28

Scene = tuple[np.ndarray, np.ndarray, np.ndarray]


def tight_crop(image: np.ndarray) -> np.ndarray:
    rows = np.flatnonzero(image.any(axis=1))
    cols = np.flatnonzero(image.any(axis=0))
    return image[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def resize_nearest(image: np.ndarray, height: int, width: int) -> np.ndarray:
    rows = (np.arange(height) * image.shape[0] / height).astype(int)
    cols = (np.arange(width) * image.shape[1] / width).astype(int)
    return image[rows[:, None], cols[None, :]]


def make_scene(
    digits: np.ndarray, labels: np.ndarray, rng: np.random.Generator
) -> Scene:
    image = np.zeros((CANVAS, CANVAS))
    boxes: list[list[float]] = []
    classes: list[int] = []
    wanted = rng.integers(1, MAX_OBJECTS + 1)
    for _ in range(50):
        if len(boxes) == wanted:
            break
        index = rng.integers(len(digits))
        digit = tight_crop(digits[index])
        side = rng.integers(MIN_SIDE, MAX_SIDE + 1)
        scale = side / max(digit.shape)
        height = max(1, round(digit.shape[0] * scale))
        width = max(1, round(digit.shape[1] * scale))
        top = rng.integers(0, CANVAS - height + 1)
        left = rng.integers(0, CANVAS - width + 1)
        box = [left, top, left + width, top + height]
        if boxes and iou_matrix(np.array([box]), np.array(boxes)).max() > 0:
            continue
        image[top:top + height, left:left + width] = resize_nearest(
            digit, height, width
        )
        boxes.append(box)
        classes.append(int(labels[index]))
    return image, np.array(boxes, dtype=float), np.array(classes)
