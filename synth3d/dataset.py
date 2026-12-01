from pathlib import Path

import numpy as np

from detection.scenes import Scene


def load_scenes(path: Path) -> list[Scene]:
    data = np.load(path)
    scenes = []
    for image, boxes, classes in zip(
        data["images"], data["boxes"], data["classes"]
    ):
        present = classes >= 0
        scenes.append((
            image.transpose(2, 0, 1).astype(np.float32) / 255,
            boxes[present].astype(float),
            classes[present].astype(int),
        ))
    return scenes
