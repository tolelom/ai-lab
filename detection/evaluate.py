from pathlib import Path

import numpy as np
import torch

from detection.evaluation import mean_average_precision, nms
from detection.grid import CLASSES, Detection, GridDetector, decode
from detection.train import make_scenes, match

MODELS = Path(__file__).resolve().parents[1] / "data" / "models"
MODEL = MODELS / "grid_detector.pt"


def summarize(
    name: str,
    detections: list[list[Detection]],
    truth: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    confident = [[d for d in found if d.score >= 0.5] for found in detections]
    hits = duplicates = 0
    for found, (boxes, classes) in zip(confident, truth):
        true_positive, duplicate = match(found, boxes, classes)
        hits += true_positive
        duplicates += duplicate
    found_count = sum(len(f) for f in confident)
    objects = sum(len(b) for b, _ in truth)
    map50 = mean_average_precision(detections, truth, CLASSES, 0.5)
    map_range = np.mean([
        mean_average_precision(detections, truth, CLASSES, t)
        for t in np.arange(0.5, 0.96, 0.05)
    ])
    print(f"{name:<22} precision {hits / found_count:.3f}"
          f"  recall {hits / objects:.3f}  duplicates {duplicates:>3}"
          f"  mAP@0.5 {map50:.3f}  mAP@0.5:0.95 {map_range:.3f}")


def main() -> None:
    model = GridDetector()
    model.load_state_dict(torch.load(MODEL))
    model.eval()
    scenes = make_scenes("t10k", 2000, seed=1)
    truth = [(boxes, classes) for _, boxes, classes in scenes]
    images = torch.from_numpy(np.stack([s[0] for s in scenes])[:, None])
    with torch.no_grad():
        logits = model(images.float())
    raw = [decode(scene_logits, threshold=0.01) for scene_logits in logits]

    summarize("no NMS", raw, truth)
    summarize("NMS per class", [nms(d, 0.5) for d in raw], truth)
    summarize(
        "NMS class-agnostic",
        [nms(d, 0.5, class_agnostic=True) for d in raw],
        truth,
    )


if __name__ == "__main__":
    main()
