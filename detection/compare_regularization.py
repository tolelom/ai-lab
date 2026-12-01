import time

import numpy as np

from detection.augment import SceneAugment, random_scene_shift
from detection.compare_box_loss import detect
from detection.evaluation import mean_average_precision
from detection.grid import CLASSES
from detection.scenes import Scene
from detection.train import make_scenes, train

SIZES = [(2000, 100), (20000, 10)]
CONFIGS: list[tuple[str, bool, SceneAugment | None]] = [
    ("base", False, None),
    ("BN", True, None),
    ("shift", False, random_scene_shift(16)),
    ("BN + shift", True, random_scene_shift(16)),
]


def strict_map(model: object, scenes: list[Scene]) -> tuple[float, float]:
    detections = detect(model, scenes)
    truth = [(boxes, classes) for _, boxes, classes in scenes]
    loose = mean_average_precision(detections, truth, CLASSES, 0.5)
    strict = float(np.mean([
        mean_average_precision(detections, truth, CLASSES, t)
        for t in np.arange(0.5, 0.96, 0.05)
    ]))
    return loose, strict


def main() -> None:
    all_train = make_scenes("train", 20000, seed=0)
    test_scenes = make_scenes("test", 2000, seed=1)
    print(f"{'scenes':>6} {'config':<11} {'train .5:.95':>12} "
          f"{'test @.5':>9} {'test .5:.95':>12} {'sec':>4}")
    for count, epochs in SIZES:
        scenes = all_train[:count]
        for name, batchnorm, augment in CONFIGS:
            started = time.perf_counter()
            model = train(
                scenes, epochs, 64, 0, "giou", 5.0, batchnorm, augment
            )
            elapsed = time.perf_counter() - started
            _, train_strict = strict_map(model, scenes[:2000])
            test_loose, test_strict = strict_map(model, test_scenes)
            print(f"{count:>6} {name:<11} {train_strict:>12.3f} "
                  f"{test_loose:>9.3f} {test_strict:>12.3f} {elapsed:>4.0f}",
                  flush=True)


if __name__ == "__main__":
    main()
