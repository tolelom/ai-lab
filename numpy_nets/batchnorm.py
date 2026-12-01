from typing import NamedTuple

import numpy as np

EPSILON = 1e-5
MOMENTUM = 0.1
CHANNEL_AXES = (0, 2, 3)


class BatchNorm(NamedTuple):
    gamma: np.ndarray
    beta: np.ndarray
    running_mean: np.ndarray
    running_var: np.ndarray


class BatchNormCache(NamedTuple):
    normalized: np.ndarray
    inv_std: np.ndarray
    gamma: np.ndarray


def per_channel(values: np.ndarray) -> np.ndarray:
    return values[None, :, None, None]


def init_batchnorm(channels: int) -> BatchNorm:
    return BatchNorm(
        np.ones(channels), np.zeros(channels),
        np.zeros(channels), np.ones(channels),
    )


def batchnorm_forward(
    x: np.ndarray, bn: BatchNorm
) -> tuple[np.ndarray, BatchNormCache]:
    mean = x.mean(axis=CHANNEL_AXES)
    var = x.var(axis=CHANNEL_AXES)
    inv_std = 1 / np.sqrt(var + EPSILON)
    normalized = (x - per_channel(mean)) * per_channel(inv_std)

    count = x.size // len(mean)
    bn.running_mean[:] = (1 - MOMENTUM) * bn.running_mean + MOMENTUM * mean
    bn.running_var[:] = (
        (1 - MOMENTUM) * bn.running_var
        + MOMENTUM * var * count / (count - 1)
    )

    out = per_channel(bn.gamma) * normalized + per_channel(bn.beta)
    return out, BatchNormCache(normalized, inv_std, bn.gamma.copy())


def batchnorm_backward(
    dout: np.ndarray, cache: BatchNormCache
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dbeta = dout.sum(axis=CHANNEL_AXES)
    dgamma = (dout * cache.normalized).sum(axis=CHANNEL_AXES)

    dnormalized = dout * per_channel(cache.gamma)
    count = dout.size // len(dbeta)
    mean_term = per_channel(dnormalized.mean(axis=CHANNEL_AXES))
    projection = per_channel(
        (dnormalized * cache.normalized).sum(axis=CHANNEL_AXES) / count
    )
    dx = per_channel(cache.inv_std) * (
        dnormalized - mean_term - cache.normalized * projection
    )
    return dx, dgamma, dbeta


def batchnorm_inference(x: np.ndarray, bn: BatchNorm) -> np.ndarray:
    inv_std = 1 / np.sqrt(bn.running_var + EPSILON)
    normalized = (x - per_channel(bn.running_mean)) * per_channel(inv_std)
    return per_channel(bn.gamma) * normalized + per_channel(bn.beta)
