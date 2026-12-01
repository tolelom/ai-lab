from typing import NamedTuple

import numpy as np

SIZE = 32
FLOOR = 28
PLAYER_WIDTH = 4
PLAYER_HEIGHT = 7
BINS = 8
HIDDEN = BINS

BACKGROUND, WALL, CRATE, PLAYER = range(4)
CLASSES = 4

Colour = tuple[float, float, float]


class Art(NamedTuple):
    sky: Colour
    floor: Colour
    wall: Colour
    crate: Colour
    player: Colour


ART_A = Art((0.4, 0.6, 0.9), (0.3, 0.25, 0.2), (0.5, 0.5, 0.5),
            (0.55, 0.35, 0.15), (0.85, 0.15, 0.15))
ART_B = Art((0.9, 0.5, 0.3), (0.2, 0.3, 0.2), (0.6, 0.2, 0.15),
            (0.2, 0.5, 0.25), (0.15, 0.3, 0.85))


class Scene(NamedTuple):
    player_x: int
    walls: tuple[tuple[int, int, int], ...]
    crates: tuple[tuple[int, int], ...]


def sample_scene(rng: np.random.Generator) -> Scene:
    walls = tuple(
        (int(rng.integers(0, SIZE - 3)), int(rng.integers(3, 9)),
         int(rng.integers(8, 23)))
        for _ in range(rng.integers(0, 3))
    )
    crates = tuple(
        (int(rng.integers(0, SIZE - 3)), int(rng.integers(3, 7)))
        for _ in range(rng.integers(0, 4))
    )
    return Scene(int(rng.integers(0, SIZE - PLAYER_WIDTH + 1)), walls, crates)


def render(
    scene: Scene, art: Art, brightness: float
) -> tuple[np.ndarray, np.ndarray, int]:
    classes = np.full((SIZE, SIZE), BACKGROUND)
    for x, side in scene.crates:
        classes[FLOOR - side:FLOOR, x:x + side] = CRATE
    left = scene.player_x
    classes[FLOOR - PLAYER_HEIGHT:FLOOR, left:left + PLAYER_WIDTH] = PLAYER
    for x, width, height in scene.walls:
        classes[FLOOR - height:FLOOR, x:x + width] = WALL

    colours = np.array([art.sky, art.wall, art.crate, art.player])
    rgb = colours[classes]
    rgb[FLOOR:] = art.floor
    rgb = np.clip(rgb * brightness, 0, 1).transpose(2, 0, 1)
    segmentation = np.eye(CLASSES)[classes].transpose(2, 0, 1)

    visible = (classes == PLAYER).sum()
    if visible * 2 < PLAYER_WIDTH * PLAYER_HEIGHT:
        label = HIDDEN
    else:
        label = (left + PLAYER_WIDTH // 2) // (SIZE // BINS)
    return rgb, segmentation, label


def dataset(
    count: int, art: Art, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rgbs, segmentations, labels = [], [], []
    for _ in range(count):
        rgb, segmentation, label = render(
            sample_scene(rng), art, float(rng.uniform(0.5, 1.2))
        )
        rgbs.append(rgb)
        segmentations.append(segmentation)
        labels.append(label)
    return np.stack(rgbs), np.stack(segmentations), np.array(labels)
