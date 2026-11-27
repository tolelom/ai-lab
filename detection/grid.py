from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from detection.scenes import CANVAS

GRID = 8
CELL = CANVAS // GRID
CLASSES = 10
BOX_WEIGHT = 5.0
EMPTY_WEIGHT = 0.5

Target = tuple[np.ndarray, np.ndarray, np.ndarray]


class Detection(NamedTuple):
    score: float
    box: np.ndarray
    cls: int


class GridDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Conv2d(64, 5 + CLASSES, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def encode_targets(boxes: np.ndarray, classes: np.ndarray) -> Target:
    obj = np.zeros((GRID, GRID))
    box = np.zeros((4, GRID, GRID))
    cls = np.full((GRID, GRID), -1)
    for (x1, y1, x2, y2), c in zip(boxes, classes):
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        i, j = int(cy // CELL), int(cx // CELL)
        if obj[i, j]:
            continue
        obj[i, j] = 1
        box[:, i, j] = [
            cx / CELL - j, cy / CELL - i,
            (x2 - x1) / CANVAS, (y2 - y1) / CANVAS,
        ]
        cls[i, j] = c
    return obj, box, cls


def detection_loss(
    logits: torch.Tensor, targets: list[Target]
) -> torch.Tensor:
    obj = torch.from_numpy(np.stack([t[0] for t in targets])).to(logits)
    box = torch.from_numpy(np.stack([t[1] for t in targets])).to(logits)
    cls = torch.from_numpy(np.stack([t[2] for t in targets]))

    weights = torch.where(obj > 0, 1.0, EMPTY_WEIGHT)
    obj_loss = F.binary_cross_entropy_with_logits(
        logits[:, 0], obj, weight=weights, reduction="sum"
    )
    positive = obj > 0
    pred_box = torch.sigmoid(logits[:, 1:5]).permute(0, 2, 3, 1)[positive]
    true_box = box.permute(0, 2, 3, 1)[positive]
    box_loss = F.mse_loss(pred_box, true_box, reduction="sum")
    class_logits = logits[:, 5:].permute(0, 2, 3, 1)[positive]
    class_loss = F.cross_entropy(
        class_logits, cls[positive], reduction="sum"
    )
    total = obj_loss + BOX_WEIGHT * box_loss + class_loss
    return total / len(targets)


def decode(logits: torch.Tensor, threshold: float) -> list[Detection]:
    with torch.no_grad():
        objectness = torch.sigmoid(logits[0])
        box = torch.sigmoid(logits[1:5])
        class_probs = torch.softmax(logits[5:], dim=0)
    detections = []
    for i, j in zip(*np.nonzero(objectness.numpy() > threshold)):
        tx, ty, tw, th = box[:, i, j].tolist()
        cx, cy = (j + tx) * CELL, (i + ty) * CELL
        w, h = tw * CANVAS, th * CANVAS
        prob, c = class_probs[:, i, j].max(dim=0)
        detections.append(Detection(
            float(objectness[i, j] * prob),
            np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]),
            int(c),
        ))
    return detections
