import tempfile
import unittest
from pathlib import Path

import numpy as np

from synth3d.dataset import load_scenes


class LoadScenesTest(unittest.TestCase):
    def test_converts_padded_arrays_into_scenes(self) -> None:
        images = np.zeros((2, 64, 64, 3), dtype=np.uint8)
        images[0, 5, 6] = [255, 0, 51]
        boxes = np.full((2, 3, 4), -1, dtype=np.int16)
        classes = np.full((2, 3), -1, dtype=np.int8)
        boxes[0, :2] = [[1, 2, 10, 12], [20, 21, 30, 33]]
        classes[0, :2] = [3, 0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "set.npz"
            np.savez(path, images=images, boxes=boxes, classes=classes)
            scenes = load_scenes(path)
        self.assertEqual(len(scenes), 2)
        image, scene_boxes, scene_classes = scenes[0]
        self.assertEqual(image.shape, (3, 64, 64))
        np.testing.assert_allclose(image[:, 5, 6], [1.0, 0.0, 0.2])
        np.testing.assert_array_equal(scene_boxes, [[1, 2, 10, 12],
                                                    [20, 21, 30, 33]])
        np.testing.assert_array_equal(scene_classes, [3, 0])
        self.assertEqual(len(scenes[1][1]), 0)


if __name__ == "__main__":
    unittest.main()
