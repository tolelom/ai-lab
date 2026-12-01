import unittest

import numpy as np
import torch

from detection.boxes import iou_matrix
from detection.grid import (
    GRID,
    GridDetector,
    decode,
    detection_loss,
    encode_targets,
    generalized_iou,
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


class GeneralizedIouTest(unittest.TestCase):
    def test_overlapping_boxes_inside_hull_equal_plain_iou(self) -> None:
        pred = np.array([[0.0, 0.0, 10.0, 10.0], [2.0, 3.0, 12.0, 9.0]])
        true = np.array([[0.0, 0.0, 10.0, 10.0], [4.0, 1.0, 10.0, 11.0]])
        giou = generalized_iou(torch.from_numpy(pred), torch.from_numpy(true))
        plain = np.diag(iou_matrix(pred, true))
        hull = np.array([100.0, 10.0 * 10.0])
        union = np.array([100.0, 60 + 60 - 6 * 6])
        expected = plain - (hull - union) / hull
        np.testing.assert_allclose(giou.numpy(), expected)
        self.assertAlmostEqual(float(giou[0]), 1.0)

    def test_disjoint_boxes_score_higher_when_closer(self) -> None:
        true = torch.tensor([[0.0, 0.0, 10.0, 10.0]] * 3)
        pred = torch.tensor([
            [12.0, 0.0, 22.0, 10.0],
            [20.0, 0.0, 30.0, 10.0],
            [40.0, 0.0, 50.0, 10.0],
        ])
        near, middle, far = generalized_iou(pred, true).tolist()
        self.assertGreater(near, middle)
        self.assertGreater(middle, far)
        self.assertLess(near, 0.0)

    def test_disjoint_boxes_still_get_a_gradient(self) -> None:
        pred = torch.tensor([[20.0, 0.0, 30.0, 10.0]], requires_grad=True)
        true = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        (1 - generalized_iou(pred, true)).sum().backward()
        self.assertGreater(float(pred.grad[0, 0]), 0.0)


class BoxLossTest(unittest.TestCase):
    def test_giou_loss_is_near_zero_for_perfect_boxes(self) -> None:
        boxes = np.array([[2.0, 8.0, 20.0, 34.0]])
        classes = np.array([7])
        targets = [encode_targets(boxes, classes)]
        logits = perfect_logits(boxes, classes)[None]
        loss = detection_loss(logits, targets, box_loss="giou")
        self.assertLess(loss.item(), 1e-3)

    def test_giou_loss_punishes_small_box_errors_more(self) -> None:
        small = np.array([[10.0, 10.0, 22.0, 22.0]])
        large = np.array([[10.0, 10.0, 38.0, 38.0]])
        losses = {}
        for name, boxes in [("small", small), ("large", large)]:
            targets = [encode_targets(boxes, np.array([1]))]
            shrunk = boxes + np.array([[1.0, 1.0, -1.0, -1.0]])
            logits = perfect_logits(shrunk, np.array([1]))[None]
            for kind in ("mse", "giou"):
                losses[name, kind] = detection_loss(
                    logits, targets, box_loss=kind
                ).item()
        self.assertAlmostEqual(
            losses["small", "mse"], losses["large", "mse"], places=6
        )
        self.assertGreater(losses["small", "giou"], losses["large", "giou"])


class ModelTest(unittest.TestCase):
    def test_output_has_one_prediction_vector_per_cell(self) -> None:
        for batchnorm in (False, True):
            with self.subTest(batchnorm=batchnorm):
                model = GridDetector(batchnorm=batchnorm)
                out = model(torch.zeros(2, 1, 64, 64))
                self.assertEqual(tuple(out.shape), (2, 15, GRID, GRID))

    def test_default_model_keeps_original_layer_layout(self) -> None:
        names = list(GridDetector().state_dict())
        self.assertEqual(names[0], "backbone.0.weight")
        self.assertEqual(len(names), 10)
        self.assertIn("backbone.9.weight", names)

    def test_width_and_depth_grow_the_backbone(self) -> None:
        def count(model: GridDetector) -> int:
            return sum(p.numel() for p in model.parameters())

        base = GridDetector(channels=3)
        wide = GridDetector(channels=3, width=2)
        deep = GridDetector(channels=3, depth=2)
        self.assertGreater(count(wide), 3 * count(base))
        self.assertGreater(count(deep), count(base))
        for model in (wide, deep):
            out = model(torch.zeros(2, 3, 64, 64))
            self.assertEqual(tuple(out.shape), (2, 15, GRID, GRID))

    def test_colour_model_takes_three_channels(self) -> None:
        out = GridDetector(channels=3)(torch.zeros(2, 3, 64, 64))
        self.assertEqual(tuple(out.shape), (2, 15, GRID, GRID))

    def test_batchnorm_model_in_eval_ignores_batch_mates(self) -> None:
        torch.manual_seed(0)
        model = GridDetector(batchnorm=True)
        model(torch.rand(8, 1, 64, 64))
        model.eval()
        images = torch.rand(4, 1, 64, 64)
        with torch.no_grad():
            together = model(images)
            alone = model(images[:1])
        torch.testing.assert_close(alone, together[:1])


if __name__ == "__main__":
    unittest.main()
