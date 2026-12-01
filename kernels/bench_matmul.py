import os
import time
from collections.abc import Callable

import numpy as np

from kernels.native import matmul, matmul_int8

SIZES = [256, 512, 1024, 2048]
COLUMNS = [
    ("ikj", "scalar"), ("ikj", "simd"), ("tiled", "simd"), ("micro", "simd"),
]
BLOCKS = [16, 32, 64, 128, 256, 512]


def best_seconds(run: Callable[[], object], budget: float = 1.0) -> float:
    run()
    times = []
    started = time.perf_counter()
    while not times or (time.perf_counter() - started < budget
                        and len(times) < 20):
        begin = time.perf_counter()
        run()
        times.append(time.perf_counter() - begin)
    return min(times)


def gflops(size: int, run: Callable[[], object]) -> float:
    return 2 * size**3 / best_seconds(run) / 1e9


def square(size: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(size, size)).astype(np.float32)
    return a, rng.normal(size=(size, size)).astype(np.float32)


def compare_kernels() -> None:
    threads = os.environ.get("OPENBLAS_NUM_THREADS", "default")
    names = [f"{k} {v}" for k, v in COLUMNS] + [f"numpy({threads})"]
    print("GFLOPS, tiled block 64")
    print(f"{'size':>5} " + " ".join(f"{n:>13}" for n in names))
    for size in SIZES:
        a, b = square(size)
        cells = [
            gflops(size, lambda k=k, v=v: matmul(a, b, k, v))
            for k, v in COLUMNS
        ]
        cells.append(gflops(size, lambda: a @ b))
        print(f"{size:>5} " + " ".join(f"{c:>13.2f}" for c in cells),
              flush=True)


def sweep_blocks(size: int) -> None:
    a, b = square(size)
    print(f"\ntiled simd, size {size}: GFLOPS by block")
    for block in BLOCKS:
        speed = gflops(size, lambda: matmul(a, b, "tiled", "simd", block))
        footprint = 3 * block * block * 4 / 1024
        print(f"  block {block:>3} (3 blocks = {footprint:>6.0f} KB): "
              f"{speed:6.2f}", flush=True)


def compare_int8() -> None:
    names = [
        "int8 naive(scalar)", "int8 naive(simd)", "int8 vnni",
        "float micro", "numpy int32",
    ]
    print("\nGOPS (multiply-adds x 2), int8 inputs, int32 sums")
    print(f"{'size':>5} " + " ".join(f"{n:>18}" for n in names))
    rng = np.random.default_rng(0)
    for size in SIZES:
        a = rng.integers(0, 128, size=(size, size), dtype=np.uint8)
        b = rng.integers(-127, 128, size=(size, size), dtype=np.int8)
        a_float, b_float = a.astype(np.float32), b.astype(np.float32)
        runs: list[Callable[[], object]] = [
            lambda: matmul_int8(a, b, "naive", "scalar"),
            lambda: matmul_int8(a, b, "naive", "simd"),
            lambda: matmul_int8(a, b, "vnni"),
            lambda: matmul(a_float, b_float, "micro", "simd"),
        ]
        if size <= 512:
            a32, b32 = a.astype(np.int32), b.astype(np.int32)
            runs.append(lambda: a32 @ b32)
        cells = [f"{gflops(size, run):>18.2f}" for run in runs]
        cells += [f"{'-':>18}"] * (len(names) - len(cells))
        print(f"{size:>5} " + " ".join(cells), flush=True)


def main() -> None:
    compare_kernels()
    sweep_blocks(2048)
    compare_int8()


if __name__ == "__main__":
    main()
