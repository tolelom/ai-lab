import unittest

import numpy as np

from detection.boxes import iou, iou_matrix


class IouTest(unittest.TestCase):
    def test_identical_boxes_overlap_fully(self) -> None:
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_disjoint_boxes_do_not_overlap(self) -> None:
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_touching_edges_count_as_no_overlap(self) -> None:
        self.assertEqual(iou((0, 0, 10, 10), (10, 0, 20, 10)), 0.0)

    def test_half_shifted_box(self) -> None:
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)

    def test_matrix_matches_pairwise(self) -> None:
        a = np.array([[0, 0, 10, 10], [5, 5, 20, 20]], dtype=float)
        b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [30, 30, 40, 40]],
                     dtype=float)
        matrix = iou_matrix(a, b)
        for i in range(2):
            for j in range(3):
                self.assertAlmostEqual(matrix[i, j], iou(a[i], b[j]))


if __name__ == "__main__":
    unittest.main()
