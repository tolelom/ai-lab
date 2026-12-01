from collections.abc import Callable

import numpy as np

Augment = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def shift_images(images: np.ndarray, dy: int, dx: int) -> np.ndarray:
    height, width = images.shape[-2:]
    out = np.zeros_like(images)
    rows_to = slice(max(dy, 0), height + min(dy, 0))
    rows_from = slice(max(-dy, 0), height + min(-dy, 0))
    cols_to = slice(max(dx, 0), width + min(dx, 0))
    cols_from = slice(max(-dx, 0), width + min(-dx, 0))
    out[..., rows_to, cols_to] = images[..., rows_from, cols_from]
    return out


def random_shift(max_shift: int) -> Augment:
    def augment(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        offsets = rng.integers(
            -max_shift, max_shift + 1, size=(len(images), 2)
        )
        return np.stack([
            shift_images(image, int(dy), int(dx))
            for image, (dy, dx) in zip(images, offsets)
        ])

    return augment


def rotate_images(
    images: np.ndarray, degrees: float | np.ndarray
) -> np.ndarray:
    height, width = images.shape[-2:]
    center_row, center_col = (height - 1) / 2, (width - 1) / 2
    angles = np.radians(np.broadcast_to(degrees, (len(images),)))
    cos = np.cos(angles)[:, None, None]
    sin = np.sin(angles)[:, None, None]
    rows, cols = np.mgrid[0:height, 0:width]
    x = cols - center_col
    y = center_row - rows
    source_cols = np.rint(cos * x + sin * y + center_col).astype(int)
    source_rows = np.rint(center_row - (-sin * x + cos * y)).astype(int)
    inside = (
        (source_rows >= 0) & (source_rows < height)
        & (source_cols >= 0) & (source_cols < width)
    )
    batch = np.arange(len(images))[:, None, None]
    picked = images[
        batch, :, source_rows.clip(0, height - 1),
        source_cols.clip(0, width - 1),
    ]
    picked = np.moveaxis(picked, -1, 1)
    return picked * inside[:, None]


def random_rotate(max_degrees: float) -> Augment:
    def augment(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        angles = rng.uniform(-max_degrees, max_degrees, size=len(images))
        return rotate_images(images, angles)

    return augment
