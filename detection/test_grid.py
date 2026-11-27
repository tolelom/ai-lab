import unittest

import numpy as np
import torch

from detection.grid import (
    GRID,
    GridDetector,
    decode,
    detection_loss,
    encode_targets,
)


def perfect_logits(boxes: np.ndarray, classes: np.ndarray) -> torch.Tensor:
    obj, box, cls = encode_targets(boxes, classes)
    eps = 1e-6
    logits = torch.full((15, GRID, GRID), -20.0, dtype=torch.float64)
    logits[0] = torch.from_numpy(np.where(obj > 0, 20.0, -20.0))
    clipped = np.clip(box, eps, 1 - eps)
    logits[1:5] = torch.from_numpy(np.log(clipped / (1 - clipped)))
    for i, j in zip(*np.nonzero(obj)):
        logits[5 + cls[i, j], i, j] = 20.0
    return logits


class EncodeDecodeTest(unittest.TestCase):
    def test_object_goes_to_cell_holding_its_center(self) -> None:
        boxes = np.array([[10.0, 20.0, 30.0, 44.0]])
        obj, box, cls = encode_targets(boxes, np.array([7]))
        self.assertEqual(obj.sum(), 1)
        self.assertEqual(obj[4, 2], 1)
        self.assertEqual(cls[4, 2], 7)
        np.testing.assert_allclose(
            box[:, 4, 2], [0.5, 0.0, 20 / 64, 24 / 64]
        )

    def test_decode_recovers_encoded_boxes(self) -> None:
        boxes = np.array([[2.0, 8.0, 20.0, 34.0], [40.0, 41.0, 60.0, 59.0]])
        classes = np.array([7, 3])
        detections = decode(perfect_logits(boxes, classes), threshold=0.5)
        self.assertEqual(len(detections), 2)
        found = sorted(detections, key=lambda d: d.box[0])
        for detection, box, cls in zip(found, boxes, classes):
            np.testing.assert_allclose(detection.box, box, atol=1e-3)
            self.assertEqual(detection.cls, cls)
            self.assertGreater(detection.score, 0.99)


class LossTest(unittest.TestCase):
    def test_perfect_prediction_costs_almost_nothing(self) -> None:
        boxes = np.array([[2.0, 8.0, 20.0, 34.0]])
        classes = np.array([7])
        targets = [encode_targets(boxes, classes)]
        logits = perfect_logits(boxes, classes)[None]
        self.assertLess(detection_loss(logits, targets).item(), 1e-3)

    def test_wrong_class_costs_more(self) -> None:
        boxes = np.array([[2.0, 8.0, 20.0, 34.0]])
        targets = [encode_targets(boxes, np.array([7]))]
        right = perfect_logits(boxes, np.array([7]))[None]
        wrong = perfect_logits(boxes, np.array([1]))[None]
        self.assertGreater(
            detection_loss(wrong, targets).item(),
            detection_loss(right, targets).item() + 1,
        )


class ModelTest(unittest.TestCase):
    def test_output_has_one_prediction_vector_per_cell(self) -> None:
        out = GridDetector()(torch.zeros(2, 1, 64, 64))
        self.assertEqual(tuple(out.shape), (2, 15, GRID, GRID))


if __name__ == "__main__":
    unittest.main()
