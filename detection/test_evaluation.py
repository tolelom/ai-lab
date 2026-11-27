import unittest

import numpy as np

from detection.evaluation import average_precision, mean_average_precision, nms
from detection.grid import Detection


def det(score: float, box: list[float], cls: int = 0) -> Detection:
    return Detection(score, np.array(box, dtype=float), cls)


class NmsTest(unittest.TestCase):
    def test_keeps_best_of_overlapping_boxes(self) -> None:
        kept = nms([det(0.6, [0, 0, 10, 10]), det(0.9, [1, 0, 11, 10])], 0.5)
        self.assertEqual([d.score for d in kept], [0.9])

    def test_keeps_boxes_that_do_not_overlap_much(self) -> None:
        kept = nms([det(0.9, [0, 0, 10, 10]), det(0.8, [8, 0, 18, 10])], 0.5)
        self.assertEqual(len(kept), 2)

    def test_different_classes_do_not_suppress_each_other(self) -> None:
        boxes = [det(0.9, [0, 0, 10, 10], 1), det(0.8, [0, 0, 10, 10], 2)]
        self.assertEqual(len(nms(boxes, 0.5)), 2)
        self.assertEqual(len(nms(boxes, 0.5, class_agnostic=True)), 1)


class AveragePrecisionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.truth = [
            (np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float),
             np.array([0, 0])),
        ]

    def test_perfect_detections_score_one(self) -> None:
        detections = [[det(0.9, [0, 0, 10, 10]), det(0.8, [20, 20, 30, 30])]]
        self.assertAlmostEqual(
            average_precision(detections, self.truth, cls=0), 1.0
        )

    def test_false_positive_ranked_in_the_middle(self) -> None:
        detections = [[
            det(0.9, [0, 0, 10, 10]),
            det(0.8, [40, 40, 50, 50]),
            det(0.7, [20, 20, 30, 30]),
        ]]
        self.assertAlmostEqual(
            average_precision(detections, self.truth, cls=0),
            0.5 * 1.0 + 0.5 * (2 / 3),
        )

    def test_duplicate_counts_as_false_positive(self) -> None:
        detections = [[
            det(0.9, [0, 0, 10, 10]),
            det(0.8, [0, 0, 10, 10]),
            det(0.7, [20, 20, 30, 30]),
        ]]
        self.assertAlmostEqual(
            average_precision(detections, self.truth, cls=0),
            0.5 * 1.0 + 0.5 * (2 / 3),
        )

    def test_missed_object_caps_recall(self) -> None:
        detections = [[det(0.9, [0, 0, 10, 10])]]
        self.assertAlmostEqual(
            average_precision(detections, self.truth, cls=0), 0.5
        )

    def test_mean_over_classes_present_in_truth(self) -> None:
        truth = [(np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float),
                  np.array([0, 1]))]
        detections = [[det(0.9, [0, 0, 10, 10], 0)]]
        self.assertAlmostEqual(
            mean_average_precision(detections, truth, classes=3), 0.5
        )


if __name__ == "__main__":
    unittest.main()
