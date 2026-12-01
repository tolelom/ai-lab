from typing import Literal, NamedTuple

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
BoxLoss = Literal["mse", "giou"]


class Detection(NamedTuple):
    score: float
    box: np.ndarray
    cls: int


BACKBONE = [(1, 16, True), (16, 32, True), (32, 64, True), (64, 64, False)]


class GridDetector(nn.Module):
    def __init__(
        self,
        batchnorm: bool = False,
        channels: int = 1,
        width: int = 1,
        depth: int = 1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = channels
        for _, stage_out, pool in BACKBONE:
            c_out = stage_out * width
            for _ in range(depth):
                layers.append(
                    nn.Conv2d(c_in, c_out, 3, padding=1, bias=not batchnorm)
                )
                if batchnorm:
                    layers.append(nn.BatchNorm2d(c_out))
                layers.append(nn.ReLU())
                c_in = c_out
            if pool:
                layers.append(nn.MaxPool2d(2))
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Conv2d(c_in, 5 + CLASSES, 1)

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


def generalized_iou(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    def area(boxes: torch.Tensor) -> torch.Tensor:
        sides = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0)
        return sides[:, 0] * sides[:, 1]

    inner = torch.cat([
        torch.maximum(pred[:, :2], true[:, :2]),
        torch.minimum(pred[:, 2:], true[:, 2:]),
    ], dim=1)
    hull = torch.cat([
        torch.minimum(pred[:, :2], true[:, :2]),
        torch.maximum(pred[:, 2:], true[:, 2:]),
    ], dim=1)
    intersection = area(inner)
    union = area(pred) + area(true) - intersection
    hull_area = area(hull)
    return intersection / union - (hull_area - union) / hull_area


def cell_boxes(encoded: torch.Tensor) -> torch.Tensor:
    centers = encoded[:, :2] * CELL
    sides = encoded[:, 2:] * CANVAS
    return torch.cat([centers - sides / 2, centers + sides / 2], dim=1)


def detection_loss(
    logits: torch.Tensor,
    targets: list[Target],
    box_loss: BoxLoss = "mse",
    box_weight: float = BOX_WEIGHT,
) -> torch.Tensor:
    obj = torch.from_numpy(np.stack([t[0] for t in targets])).to(logits)
    box = torch.from_numpy(np.stack([t[1] for t in targets])).to(logits)
    cls = torch.from_numpy(np.stack([t[2] for t in targets])).to(logits.device)

    weights = torch.where(obj > 0, 1.0, EMPTY_WEIGHT)
    obj_loss = F.binary_cross_entropy_with_logits(
        logits[:, 0], obj, weight=weights, reduction="sum"
    )
    positive = obj > 0
    pred_box = torch.sigmoid(logits[:, 1:5]).permute(0, 2, 3, 1)[positive]
    true_box = box.permute(0, 2, 3, 1)[positive]
    if box_loss == "mse":
        box_cost = F.mse_loss(pred_box, true_box, reduction="sum")
    else:
        box_cost = (
            1 - generalized_iou(cell_boxes(pred_box), cell_boxes(true_box))
        ).sum()
    class_logits = logits[:, 5:].permute(0, 2, 3, 1)[positive]
    class_loss = F.cross_entropy(
        class_logits, cls[positive], reduction="sum"
    )
    total = obj_loss + box_weight * box_cost + class_loss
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
