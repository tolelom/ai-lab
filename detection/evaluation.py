import numpy as np

from detection.boxes import iou_matrix
from detection.grid import Detection

Truth = tuple[np.ndarray, np.ndarray]


def nms(
    detections: list[Detection],
    iou_threshold: float,
    class_agnostic: bool = False,
) -> list[Detection]:
    kept: list[Detection] = []
    for candidate in sorted(detections, key=lambda d: -d.score):
        rivals = [
            k for k in kept if class_agnostic or k.cls == candidate.cls
        ]
        if rivals:
            boxes = np.stack([k.box for k in rivals])
            if iou_matrix(candidate.box[None], boxes).max() > iou_threshold:
                continue
        kept.append(candidate)
    return kept


def average_precision(
    detections: list[list[Detection]],
    truth: list[Truth],
    cls: int,
    iou_threshold: float = 0.5,
) -> float:
    gt_boxes = [boxes[classes == cls] for boxes, classes in truth]
    total = sum(len(b) for b in gt_boxes)
    ranked = sorted(
        (
            (d.score, image, d.box)
            for image, found in enumerate(detections)
            for d in found
            if d.cls == cls
        ),
        key=lambda item: -item[0],
    )
    taken = [np.zeros(len(b), dtype=bool) for b in gt_boxes]
    hits = []
    for _, image, box in ranked:
        boxes = gt_boxes[image]
        hit = False
        if len(boxes):
            overlaps = iou_matrix(box[None], boxes)[0]
            overlaps[taken[image]] = -1
            best = int(np.argmax(overlaps))
            if overlaps[best] >= iou_threshold:
                taken[image][best] = True
                hit = True
        hits.append(hit)

    true_positive = np.cumsum(hits)
    precision = true_positive / np.arange(1, len(hits) + 1)
    recall = true_positive / total
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    recall_steps = np.diff(np.concatenate([[0.0], recall]))
    return float(np.sum(recall_steps * envelope))


def mean_average_precision(
    detections: list[list[Detection]],
    truth: list[Truth],
    classes: int,
    iou_threshold: float = 0.5,
) -> float:
    present = sorted({int(c) for _, labels in truth for c in labels})
    scores = [
        average_precision(detections, truth, c, iou_threshold)
        for c in present
        if c < classes
    ]
    return float(np.mean(scores))
