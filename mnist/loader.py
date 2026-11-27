import gzip
import struct
from pathlib import Path
from typing import Literal

import numpy as np

from data_paths import MNIST_DIR

IMAGES_MAGIC = 2051
LABELS_MAGIC = 2049
SIDE = 28
FILE_PREFIX = {"train": "train", "test": "t10k"}

Split = Literal["train", "test"]


def load_vectors(
    split: Split, directory: Path = MNIST_DIR
) -> tuple[np.ndarray, np.ndarray]:
    prefix = FILE_PREFIX[split]
    images = read_images(directory / f"{prefix}-images-idx3-ubyte.gz")
    labels = read_labels(directory / f"{prefix}-labels-idx1-ubyte.gz")
    return images, labels


def load_image_batch(
    split: Split, directory: Path = MNIST_DIR
) -> tuple[np.ndarray, np.ndarray]:
    vectors, labels = load_vectors(split, directory)
    return vectors.reshape(-1, 1, SIDE, SIDE), labels


def read_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != IMAGES_MAGIC:
            raise ValueError(f"not an image file: magic {magic}")
        pixels = np.frombuffer(f.read(), dtype=np.uint8)
    return pixels.reshape(count, rows * cols) / 255.0


def read_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != LABELS_MAGIC:
            raise ValueError(f"not a label file: magic {magic}")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels.reshape(count).astype(np.int64)
