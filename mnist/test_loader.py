import gzip
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mnist.loader import (
    load_image_batch,
    load_vectors,
    read_images,
    read_labels,
)


def write_gz(path: Path, payload: bytes) -> None:
    with gzip.open(path, "wb") as f:
        f.write(payload)


class ReadImagesTest(unittest.TestCase):
    def test_reads_images_as_floats_between_zero_and_one(self) -> None:
        pixels = bytes([0, 255, 51, 102] * 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.gz"
            write_gz(path, struct.pack(">IIII", 2051, 2, 2, 2) + pixels)
            images = read_images(path)

        self.assertEqual(images.shape, (2, 4))
        self.assertEqual(images.dtype, np.float64)
        np.testing.assert_allclose(images[0], [0.0, 1.0, 0.2, 0.4])

    def test_rejects_wrong_magic_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "images.gz"
            write_gz(path, struct.pack(">IIII", 2049, 1, 1, 1) + b"\x00")
            with self.assertRaises(ValueError):
                read_images(path)


class ReadLabelsTest(unittest.TestCase):
    def test_reads_labels_as_integers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.gz"
            write_gz(path, struct.pack(">II", 2049, 3) + bytes([7, 0, 9]))
            labels = read_labels(path)

        np.testing.assert_array_equal(labels, [7, 0, 9])

    def test_rejects_wrong_magic_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.gz"
            write_gz(path, struct.pack(">II", 2051, 1) + b"\x00")
            with self.assertRaises(ValueError):
                read_labels(path)



def write_split(directory: Path, prefix: str, count: int) -> None:
    pixels = bytes((i * 7) % 256 for i in range(count * 28 * 28))
    write_gz(
        directory / f"{prefix}-images-idx3-ubyte.gz",
        struct.pack(">IIII", 2051, count, 28, 28) + pixels,
    )
    write_gz(
        directory / f"{prefix}-labels-idx1-ubyte.gz",
        struct.pack(">II", 2049, count) + bytes(range(count)),
    )


class LoadSplitTest(unittest.TestCase):
    def test_test_split_reads_t10k_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_split(Path(tmp), "train", 3)
            write_split(Path(tmp), "t10k", 2)
            images, labels = load_vectors("test", Path(tmp))
        self.assertEqual(images.shape, (2, 784))
        np.testing.assert_array_equal(labels, [0, 1])

    def test_image_batch_has_channel_axis_and_same_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_split(Path(tmp), "train", 3)
            vectors, _ = load_vectors("train", Path(tmp))
            images, labels = load_image_batch("train", Path(tmp))
        self.assertEqual(images.shape, (3, 1, 28, 28))
        np.testing.assert_array_equal(images.reshape(3, 784), vectors)
        np.testing.assert_array_equal(labels, [0, 1, 2])

if __name__ == "__main__":
    unittest.main()
