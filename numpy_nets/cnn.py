from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from numpy_nets.dense import cross_entropy, one_hot, softmax

KERNEL = 3


class CNNParams(NamedTuple):
    kernels: np.ndarray
    conv_biases: np.ndarray
    dense_weights: np.ndarray
    dense_biases: np.ndarray


class ConvCache(NamedTuple):
    columns: np.ndarray
    kernels: np.ndarray
    input_shape: tuple[int, ...]


class PoolCache(NamedTuple):
    winners: np.ndarray
    input_shape: tuple[int, ...]


class ForwardCache(NamedTuple):
    conv: ConvCache
    conv_out: np.ndarray
    pool: PoolCache
    flat: np.ndarray


def im2col(x: np.ndarray, kh: int, kw: int) -> np.ndarray:
    windows = sliding_window_view(x, (kh, kw), axis=(2, 3))
    batch, channels, out_h, out_w = windows.shape[:4]
    columns = windows.transpose(0, 2, 3, 1, 4, 5)
    return columns.reshape(batch * out_h * out_w, channels * kh * kw)


def conv_forward(
    x: np.ndarray, kernels: np.ndarray, biases: np.ndarray
) -> tuple[np.ndarray, ConvCache]:
    batch, _, height, width = x.shape
    out_channels, _, kh, kw = kernels.shape
    out_h, out_w = height - kh + 1, width - kw + 1
    columns = im2col(x, kh, kw)
    out = columns @ kernels.reshape(out_channels, -1).T + biases
    out = out.reshape(batch, out_h, out_w, out_channels)
    return out.transpose(0, 3, 1, 2), ConvCache(columns, kernels, x.shape)


def conv_backward(
    dout: np.ndarray, cache: ConvCache
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out_channels, channels, kh, kw = cache.kernels.shape
    batch, _, out_h, out_w = dout.shape
    dout_rows = dout.transpose(0, 2, 3, 1).reshape(-1, out_channels)

    dkernels = (dout_rows.T @ cache.columns).reshape(cache.kernels.shape)
    dbiases = dout_rows.sum(axis=0)

    dcolumns = dout_rows @ cache.kernels.reshape(out_channels, -1)
    dcolumns = dcolumns.reshape(batch, out_h, out_w, channels, kh, kw)
    dx = np.zeros(cache.input_shape)
    for i in range(kh):
        for j in range(kw):
            dx[:, :, i:i + out_h, j:j + out_w] += (
                dcolumns[:, :, :, :, i, j].transpose(0, 3, 1, 2)
            )
    return dx, dkernels, dbiases


def maxpool_forward(x: np.ndarray) -> tuple[np.ndarray, PoolCache]:
    batch, channels, height, width = x.shape
    out_h, out_w = height // 2, width // 2
    blocks = x[:, :, :out_h * 2, :out_w * 2]
    blocks = blocks.reshape(batch, channels, out_h, 2, out_w, 2)
    blocks = blocks.transpose(0, 1, 2, 4, 3, 5).reshape(
        batch, channels, out_h, out_w, 4
    )
    winners = blocks.argmax(axis=-1)
    out = np.take_along_axis(blocks, winners[..., None], axis=-1)[..., 0]
    return out, PoolCache(winners, x.shape)


def maxpool_backward(dout: np.ndarray, cache: PoolCache) -> np.ndarray:
    batch, channels, out_h, out_w = dout.shape
    dblocks = np.zeros((batch, channels, out_h, out_w, 4))
    np.put_along_axis(
        dblocks, cache.winners[..., None], dout[..., None], axis=-1
    )
    dblocks = dblocks.reshape(batch, channels, out_h, out_w, 2, 2)
    dblocks = dblocks.transpose(0, 1, 2, 4, 3, 5).reshape(
        batch, channels, out_h * 2, out_w * 2
    )
    dx = np.zeros(cache.input_shape)
    dx[:, :, :out_h * 2, :out_w * 2] = dblocks
    return dx


def init_cnn(
    channels: int, image_size: int, classes: int, seed: int
) -> CNNParams:
    rng = np.random.default_rng(seed)
    pooled = (image_size - KERNEL + 1) // 2
    flat_size = channels * pooled * pooled
    kernels = rng.normal(size=(channels, 1, KERNEL, KERNEL))
    dense = rng.normal(size=(flat_size, classes))
    return CNNParams(
        kernels * np.sqrt(2 / KERNEL**2),
        np.zeros(channels),
        dense * np.sqrt(1 / flat_size),
        np.zeros(classes),
    )


def cnn_forward(
    x: np.ndarray, params: CNNParams
) -> tuple[np.ndarray, ForwardCache]:
    conv_out, conv_cache = conv_forward(
        x, params.kernels, params.conv_biases
    )
    relu_out = np.maximum(conv_out, 0)
    pooled, pool_cache = maxpool_forward(relu_out)
    flat = pooled.reshape(len(x), -1)
    probs = softmax(flat @ params.dense_weights + params.dense_biases)
    return probs, ForwardCache(conv_cache, conv_out, pool_cache, flat)


def cnn_backward(
    probs: np.ndarray,
    targets: np.ndarray,
    cache: ForwardCache,
    params: CNNParams,
) -> CNNParams:
    dlogits = (probs - targets) / len(probs)
    ddense_weights = cache.flat.T @ dlogits
    ddense_biases = dlogits.sum(axis=0)

    dflat = dlogits @ params.dense_weights.T
    dpooled = dflat.reshape(
        cache.pool.winners.shape[:4]
    )
    drelu = maxpool_backward(dpooled, cache.pool)
    dconv = drelu * (cache.conv_out > 0)
    _, dkernels, dconv_biases = conv_backward(dconv, cache.conv)
    return CNNParams(dkernels, dconv_biases, ddense_weights, ddense_biases)


def cnn_accuracy(
    x: np.ndarray, labels: np.ndarray, params: CNNParams
) -> float:
    correct = 0
    for start in range(0, len(x), 1000):
        probs, _ = cnn_forward(x[start:start + 1000], params)
        correct += int(
            (probs.argmax(axis=1) == labels[start:start + 1000]).sum()
        )
    return correct / len(x)


def train_cnn(
    x: np.ndarray,
    labels: np.ndarray,
    channels: int,
    classes: int,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    seed: int,
) -> tuple[CNNParams, list[float]]:
    rng = np.random.default_rng(seed)
    params = init_cnn(channels, x.shape[-1], classes, seed)
    targets = one_hot(labels, classes)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        batch_losses = []
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            probs, cache = cnn_forward(x[batch], params)
            batch_losses.append(cross_entropy(probs, targets[batch]))
            grads = cnn_backward(probs, targets[batch], cache, params)
            params = CNNParams(
                *(p - learning_rate * g for p, g in zip(params, grads))
            )
        history.append(float(np.mean(batch_losses)))
    return params, history
