from typing import NamedTuple

import numpy as np

SIZE = 28
CENTER = (SIZE - 1) / 2

Range = tuple[float, float]


def ellipse(cx: float, cy: float, rx: float, ry: float, points: int = 14
            ) -> list[tuple[float, float]]:
    angles = np.linspace(0, 2 * np.pi, points + 1)
    return [(cx + rx * np.cos(a), cy + ry * np.sin(a)) for a in angles]


GLYPHS: dict[int, list[list[tuple[float, float]]]] = {
    0: [ellipse(0.5, 0.5, 0.45, 0.5)],
    1: [[(0.3, 0.2), (0.55, 0.0), (0.55, 1.0)]],
    2: [[(0.1, 0.25), (0.3, 0.03), (0.6, 0.0), (0.85, 0.2), (0.8, 0.45),
         (0.1, 1.0), (0.95, 1.0)]],
    3: [[(0.1, 0.1), (0.5, 0.0), (0.85, 0.15), (0.8, 0.4), (0.4, 0.5),
         (0.85, 0.6), (0.9, 0.88), (0.5, 1.0), (0.1, 0.9)]],
    4: [[(0.7, 1.0), (0.7, 0.0), (0.05, 0.7), (0.95, 0.7)]],
    5: [[(0.85, 0.0), (0.2, 0.0), (0.15, 0.45), (0.6, 0.38), (0.88, 0.6),
         (0.8, 0.9), (0.5, 1.0), (0.1, 0.9)]],
    6: [[(0.75, 0.0), (0.35, 0.2), (0.12, 0.6), (0.25, 0.95), (0.6, 1.0),
         (0.88, 0.75), (0.7, 0.5), (0.35, 0.5), (0.15, 0.65)]],
    7: [[(0.05, 0.0), (0.95, 0.0), (0.4, 1.0)]],
    8: [ellipse(0.5, 0.24, 0.32, 0.24), ellipse(0.5, 0.73, 0.4, 0.27)],
    9: [ellipse(0.48, 0.3, 0.35, 0.3), [(0.83, 0.3), (0.65, 1.0)]],
}


class Style(NamedTuple):
    height: Range
    aspect: Range
    slant: Range
    rotation: Range
    width: Range
    jitter: float
    shift: float
    brightness: Range
    margin: float


PLAIN = Style((20, 20), (0.6, 0.6), (0, 0), (0, 0), (2.5, 2.5), 0.0, 0.0,
              (1.0, 1.0), 2.5)
RANDOMIZED = Style((15, 22), (0.4, 0.85), (-0.35, 0.35), (-15, 15),
                   (1.3, 3.8), 0.035, 2.5, (0.6, 1.0), 2.5)
FILLED = RANDOMIZED._replace(height=(28, 28), margin=-0.5)


def draw_segments(points: np.ndarray, width: float) -> np.ndarray:
    rows, cols = np.mgrid[0:SIZE, 0:SIZE]
    pixels = np.stack([cols, rows], axis=-1).astype(float)
    image = np.zeros((SIZE, SIZE))
    for start, end in zip(points[:-1], points[1:]):
        direction = end - start
        length = max(float(direction @ direction), 1e-9)
        t = np.clip(((pixels - start) @ direction) / length, 0, 1)
        nearest = start + t[..., None] * direction
        distance = np.linalg.norm(pixels - nearest, axis=-1)
        image = np.maximum(image, np.clip(width / 2 + 0.5 - distance, 0, 1))
    return image


def render_digit(
    digit: int, style: Style, rng: np.random.Generator
) -> np.ndarray:
    height = rng.uniform(*style.height)
    aspect = rng.uniform(*style.aspect)
    slant = rng.uniform(*style.slant)
    angle = np.radians(rng.uniform(*style.rotation))
    width = rng.uniform(*style.width)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])

    strokes = []
    for stroke in GLYPHS[digit]:
        unit = np.array(stroke) - 0.5
        unit = unit + rng.normal(0, style.jitter, unit.shape) * (
            style.jitter > 0
        )
        scaled = unit * np.array([aspect * height, height])
        scaled[:, 0] += slant * scaled[:, 1]
        strokes.append(scaled @ rotation.T)

    allowed = CENTER - style.margin
    corners = np.concatenate(strokes)
    extent = np.abs(corners).max(axis=0) + width / 2
    shrink = min(1.0, *(allowed / extent))
    room = np.maximum(allowed - extent * shrink, 0)
    offset = rng.uniform(-1, 1, 2) * np.minimum(style.shift, room)

    image = np.zeros((SIZE, SIZE))
    for stroke in strokes:
        points = stroke * shrink + CENTER + offset
        image = np.maximum(image, draw_segments(points, width * shrink))
    return image * rng.uniform(*style.brightness)


def synthetic_batch(
    count: int, style: Style, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.arange(count) % 10
    images = np.stack([render_digit(int(d), style, rng) for d in labels])
    return images[:, None], labels
