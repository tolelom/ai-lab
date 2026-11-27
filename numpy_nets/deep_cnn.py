from pathlib import Path
from typing import NamedTuple

import numpy as np

from numpy_nets.cnn import (
    KERNEL,
    ConvCache,
    PoolCache,
    conv_backward,
    conv_forward,
    maxpool_backward,
    maxpool_forward,
)
from numpy_nets.dense import cross_entropy, one_hot, softmax


class ConvParams(NamedTuple):
    kernels: np.ndarray
    biases: np.ndarray


class DeepCNN(NamedTuple):
    convs: list[ConvParams]
    dense_weights: np.ndarray
    dense_biases: np.ndarray


class BlockCache(NamedTuple):
    conv: ConvCache
    conv_out: np.ndarray
    pool: PoolCache


class DeepCache(NamedTuple):
    blocks: list[BlockCache]
    flat: np.ndarray


def init_deep_cnn(
    channels: list[int], image_size: int, classes: int, seed: int
) -> DeepCNN:
    rng = np.random.default_rng(seed)
    convs = []
    size = image_size
    for c_in, c_out in zip(channels, channels[1:]):
        fan_in = c_in * KERNEL * KERNEL
        kernels = rng.normal(size=(c_out, c_in, KERNEL, KERNEL))
        convs.append(
            ConvParams(kernels * np.sqrt(2 / fan_in), np.zeros(c_out))
        )
        size = (size - KERNEL + 1) // 2
    flat_size = channels[-1] * size * size
    dense = rng.normal(size=(flat_size, classes)) * np.sqrt(1 / flat_size)
    return DeepCNN(convs, dense, np.zeros(classes))


def deep_forward(
    x: np.ndarray, model: DeepCNN
) -> tuple[np.ndarray, DeepCache]:
    blocks = []
    h = x
    for kernels, biases in model.convs:
        conv_out, conv_cache = conv_forward(h, kernels, biases)
        h, pool_cache = maxpool_forward(np.maximum(conv_out, 0))
        blocks.append(BlockCache(conv_cache, conv_out, pool_cache))
    flat = h.reshape(len(x), -1)
    probs = softmax(flat @ model.dense_weights + model.dense_biases)
    return probs, DeepCache(blocks, flat)


def deep_backward(
    probs: np.ndarray,
    targets: np.ndarray,
    cache: DeepCache,
    model: DeepCNN,
) -> DeepCNN:
    dlogits = (probs - targets) / len(probs)
    ddense_weights = cache.flat.T @ dlogits
    ddense_biases = dlogits.sum(axis=0)

    dh = (dlogits @ model.dense_weights.T).reshape(
        cache.blocks[-1].pool.winners.shape[:4]
    )
    conv_grads = []
    for block in reversed(cache.blocks):
        drelu = maxpool_backward(dh, block.pool)
        dconv = drelu * (block.conv_out > 0)
        dh, dkernels, dbiases = conv_backward(dconv, block.conv)
        conv_grads.append(ConvParams(dkernels, dbiases))
    conv_grads.reverse()
    return DeepCNN(conv_grads, ddense_weights, ddense_biases)


def deep_accuracy(x: np.ndarray, labels: np.ndarray, model: DeepCNN) -> float:
    correct = 0
    for start in range(0, len(x), 1000):
        probs, _ = deep_forward(x[start:start + 1000], model)
        correct += int(
            (probs.argmax(axis=1) == labels[start:start + 1000]).sum()
        )
    return correct / len(x)


def step(model: DeepCNN, grads: DeepCNN, learning_rate: float) -> DeepCNN:
    convs = [
        ConvParams(k - learning_rate * gk, b - learning_rate * gb)
        for (k, b), (gk, gb) in zip(model.convs, grads.convs)
    ]
    return DeepCNN(
        convs,
        model.dense_weights - learning_rate * grads.dense_weights,
        model.dense_biases - learning_rate * grads.dense_biases,
    )


def train_deep_cnn(
    x: np.ndarray,
    labels: np.ndarray,
    channels: list[int],
    classes: int,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    seed: int,
) -> tuple[DeepCNN, list[float]]:
    rng = np.random.default_rng(seed)
    model = init_deep_cnn(channels, x.shape[-1], classes, seed)
    targets = one_hot(labels, classes)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        batch_losses = []
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            probs, cache = deep_forward(x[batch], model)
            batch_losses.append(cross_entropy(probs, targets[batch]))
            grads = deep_backward(probs, targets[batch], cache, model)
            model = step(model, grads, learning_rate)
        history.append(float(np.mean(batch_losses)))
    return model, history


def save_model(path: Path, model: DeepCNN) -> None:
    arrays = {"dense_weights": model.dense_weights,
              "dense_biases": model.dense_biases}
    for i, (kernels, biases) in enumerate(model.convs):
        arrays[f"conv{i}_kernels"] = kernels
        arrays[f"conv{i}_biases"] = biases
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_model(path: Path) -> DeepCNN:
    data = np.load(path)
    count = sum(1 for key in data.files if key.endswith("_kernels"))
    convs = [
        ConvParams(data[f"conv{i}_kernels"], data[f"conv{i}_biases"])
        for i in range(count)
    ]
    return DeepCNN(convs, data["dense_weights"], data["dense_biases"])
