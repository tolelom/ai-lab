import ctypes
import subprocess
from pathlib import Path

import numpy as np

SOURCES = [
    Path(__file__).with_name("matmul.cpp"),
    Path(__file__).with_name("matmul_int8.cpp"),
]
BUILD_DIR = Path(__file__).parent / "build"
COMMON_FLAGS = ["-shared", "-fPIC"]
VARIANTS = {
    "scalar": ["-O2", "-fno-tree-vectorize"],
    "simd": ["-O3", "-march=native"],
}
KERNELS = ("ijk", "ikj", "tiled", "micro")
INT8_KERNELS = ("naive", "vnni")

FloatArray = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
Uint8Array = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
Int8Array = np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS")
Int32Array = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")


def build(variant: str) -> Path:
    library = BUILD_DIR / f"libmatmul_{variant}.so"
    newest = max(source.stat().st_mtime for source in SOURCES)
    if library.exists() and library.stat().st_mtime > newest:
        return library
    BUILD_DIR.mkdir(exist_ok=True)
    subprocess.run(
        ["g++", *VARIANTS[variant], *COMMON_FLAGS,
         *map(str, SOURCES), "-o", str(library)],
        check=True,
    )
    return library


def load(variant: str) -> ctypes.CDLL:
    library = ctypes.CDLL(str(build(variant)))
    for kernel in KERNELS:
        function = getattr(library, f"matmul_{kernel}")
        function.argtypes = [
            FloatArray, FloatArray, FloatArray,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        function.restype = None
    for kernel in INT8_KERNELS:
        function = getattr(library, f"matmul_int8_{kernel}")
        function.argtypes = [
            Uint8Array, Int8Array, Int32Array,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        function.restype = None
    return library


LIBRARIES = {variant: load(variant) for variant in VARIANTS}


def matmul(
    a: np.ndarray,
    b: np.ndarray,
    kernel: str,
    variant: str = "scalar",
    block: int = 64,
) -> np.ndarray:
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"cannot multiply {a.shape} by {b.shape}")
    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)
    out = np.empty((a.shape[0], b.shape[1]), dtype=np.float32)
    function = getattr(LIBRARIES[variant], f"matmul_{kernel}")
    function(a, b, out, *a.shape, b.shape[1], block)
    return out


def matmul_int8(
    a: np.ndarray, b: np.ndarray, kernel: str, variant: str = "simd"
) -> np.ndarray:
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"cannot multiply {a.shape} by {b.shape}")
    a = np.ascontiguousarray(a, dtype=np.uint8)
    b = np.ascontiguousarray(b, dtype=np.int8)
    out = np.empty((a.shape[0], b.shape[1]), dtype=np.int32)
    function = getattr(LIBRARIES[variant], f"matmul_int8_{kernel}")
    function(a, b, out, *a.shape, b.shape[1])
    return out


def unsigned_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.min() < 0:
        raise ValueError("left operand must be non-negative for uint8 VNNI")
    return matmul_int8(a.astype(np.uint8), b, "vnni")
