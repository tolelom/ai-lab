import time

import numpy as np
import torch

from detection.boxes import iou_matrix
from detection.evaluation import mean_average_precision, nms
from detection.grid import CLASSES, BoxLoss, Detection, GridDetector, decode
from detection.train import (
    Scene,
    make_scenes,
    model_device,
    scene_images,
    train,
)

RUNS: list[tuple[str, BoxLoss, float]] = [
    ("mse w5", "mse", 5.0),
    ("mse w50", "mse", 50.0),
    ("giou w5", "giou", 5.0),
]
THRESHOLDS = (0.5, 0.75, 0.9)


def detect(model: GridDetector, scenes: list[Scene]) -> list[list[Detection]]:
    model.eval()
    with torch.no_grad():
        logits = model(scene_images(scenes).to(model_device(model))).cpu()
    return [nms(decode(scene_logits, 0.01), 0.5) for scene_logits in logits]


def matched_iou(
    detections: list[list[Detection]], scenes: list[Scene]
) -> float:
    overlaps = []
    for found, (_, boxes, classes) in zip(detections, scenes):
        confident = [d for d in found if d.score >= 0.5]
        for box, cls in zip(boxes, classes):
            same = [d.box for d in confident if d.cls == cls]
            if same:
                best = iou_matrix(np.array(same), box[None]).max()
                if best >= 0.3:
                    overlaps.append(best)
    return float(np.mean(overlaps))


def main() -> None:
    train_scenes = make_scenes("train", 20000, seed=0)
    test_scenes = make_scenes("test", 2000, seed=1)
    truth = [(boxes, classes) for _, boxes, classes in test_scenes]
    columns = " ".join(f"{f'mAP@{t}':>9}" for t in THRESHOLDS)
    print(f"{'box loss':<9} {columns} {'@.5:.95':>8} {'IoU':>6} {'sec':>4}")
    for name, box_loss, box_weight in RUNS:
        started = time.perf_counter()
        model = train(train_scenes, 10, 64, 0, box_loss, box_weight)
        elapsed = time.perf_counter() - started
        detections = detect(model, test_scenes)
        scores = [
            mean_average_precision(detections, truth, CLASSES, t)
            for t in THRESHOLDS
        ]
        strict = np.mean([
            mean_average_precision(detections, truth, CLASSES, t)
            for t in np.arange(0.5, 0.96, 0.05)
        ])
        row = " ".join(f"{s:>9.3f}" for s in scores)
        print(f"{name:<9} {row} {strict:>8.3f} "
              f"{matched_iou(detections, test_scenes):>6.3f} "
              f"{elapsed:>4.0f}", flush=True)


if __name__ == "__main__":
    main()
