import gzip
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mnist.loader import load_images, load_labels


def write_gz(path: Path, payload: bytes) -> None:
    with gzip.open(path, "wb") as f:
        f.write(payload)


class LoadImagesTest(unittest.TestCase):
    def test_reads_images_as_floats_between_zero_and_one(self) -> None:
        pixels = bytes([0, 255, 51, 102] * 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.gz"
            write_gz(path, struct.pack(">IIII", 2051, 2, 2, 2) + pixels)
            images = load_images(path)

        self.assertEqual(images.shape, (2, 4))
        self.assertEqual(images.dtype, np.float64)
        np.testing.assert_allclose(images[0], [0.0, 1.0, 0.2, 0.4])

    def test_rejects_wrong_magic_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.gz"
            write_gz(path, struct.pack(">IIII", 2049, 1, 1, 1) + b"\x00")
            with self.assertRaises(ValueError):
                load_images(path)


class LoadLabelsTest(unittest.TestCase):
    def test_reads_labels_as_integers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.gz"
            write_gz(path, struct.pack(">II", 2049, 3) + bytes([7, 0, 9]))
            labels = load_labels(path)

        np.testing.assert_array_equal(labels, [7, 0, 9])

    def test_rejects_wrong_magic_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.gz"
            write_gz(path, struct.pack(">II", 2051, 1) + b"\x00")
            with self.assertRaises(ValueError):
                load_labels(path)


if __name__ == "__main__":
    unittest.main()
