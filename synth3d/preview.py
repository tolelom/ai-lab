import struct
import zlib
from pathlib import Path

import numpy as np

from data_paths import DATA_DIR

SYNTH_DIR = DATA_DIR / "synth3d" / "v1"
SETS = ["train_plain", "train_flat", "train_random", "test_random"]
BOX_COLOURS = np.array([
    [255, 60, 60], [60, 255, 60], [60, 140, 255], [255, 230, 40],
], dtype=np.uint8)
SCALE = 4
COLUMNS = 8
ROWS = 4


def write_png(path: Path, image: np.ndarray) -> None:
    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    )


def tile(image: np.ndarray, boxes: np.ndarray, classes: np.ndarray
         ) -> np.ndarray:
    big = image.repeat(SCALE, axis=0).repeat(SCALE, axis=1).copy()
    for (x1, y1, x2, y2), cls in zip(boxes * SCALE, classes):
        if cls < 0:
            continue
        colour = BOX_COLOURS[cls]
        big[y1, x1:x2] = big[y2 - 1, x1:x2] = colour
        big[y1:y2, x1] = big[y1:y2, x2 - 1] = colour
    return big


def main() -> None:
    out_dir = SYNTH_DIR.parent / "previews"
    out_dir.mkdir(exist_ok=True)
    for name in SETS:
        data = np.load(SYNTH_DIR / f"{name}.npz")
        tiles = [
            tile(data["images"][i], data["boxes"][i], data["classes"][i])
            for i in range(COLUMNS * ROWS)
        ]
        rows = [np.concatenate(tiles[r * COLUMNS:(r + 1) * COLUMNS], axis=1)
                for r in range(ROWS)]
        path = out_dir / f"{name}.png"
        write_png(path, np.concatenate(rows, axis=0))
        print(path)


if __name__ == "__main__":
    main()
