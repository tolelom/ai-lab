import numpy as np


def quantize(
    weights: np.ndarray, bits: int, per_channel: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    levels = 2 ** (bits - 1) - 1
    if per_channel:
        max_abs = np.abs(weights).max(axis=0)
    else:
        max_abs = np.abs(weights).max()
    scale = np.asarray(max_abs / levels)
    q = np.clip(np.round(weights / scale), -levels, levels)
    return q.astype(np.int8), scale


def dequantize(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return q.astype(np.float64) * scale
