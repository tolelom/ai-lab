import numpy as np


def conv2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    out_h = image.shape[0] - kh + 1
    out_w = image.shape[1] - kw + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            window = image[i:i + kh, j:j + kw]
            out[i, j] = np.sum(window * kernel)
    return out


def conv_layer(
    x: np.ndarray, kernels: np.ndarray, biases: np.ndarray
) -> np.ndarray:
    batch, in_channels, height, width = x.shape
    out_channels, kernel_in_channels, kh, kw = kernels.shape
    if in_channels != kernel_in_channels:
        raise ValueError(
            f"input has {in_channels} channels, kernels expect "
            f"{kernel_in_channels}"
        )
    out = np.zeros((batch, out_channels, height - kh + 1, width - kw + 1))
    for n in range(batch):
        for o in range(out_channels):
            for c in range(in_channels):
                out[n, o] += conv2d(x[n, c], kernels[o, c])
            out[n, o] += biases[o]
    return out
