from pathlib import Path
from typing import NamedTuple

import numpy as np

from numpy_nets.augment import Augment
from numpy_nets.batchnorm import (
    EPSILON,
    BatchNorm,
    BatchNormCache,
    batchnorm_backward,
    batchnorm_forward,
    batchnorm_inference,
    init_batchnorm,
)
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
from numpy_nets.optimizers import Optimizer


class ConvParams(NamedTuple):
    kernels: np.ndarray
    biases: np.ndarray


class DeepCNN(NamedTuple):
    convs: list[ConvParams]
    dense_weights: np.ndarray
    dense_biases: np.ndarray
    norms: tuple[BatchNorm, ...] = ()


class BlockCache(NamedTuple):
    conv: ConvCache
    norm: BatchNormCache | None
    pre_relu: np.ndarray
    pool: PoolCache


class DeepCache(NamedTuple):
    blocks: list[BlockCache]
    flat: np.ndarray


def init_deep_cnn(
    channels: list[int],
    image_size: int,
    classes: int,
    seed: int,
    batchnorm: bool = False,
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
    norms = tuple(init_batchnorm(c) for c in channels[1:] if batchnorm)
    return DeepCNN(convs, dense, np.zeros(classes), norms)


def deep_forward(
    x: np.ndarray, model: DeepCNN, training: bool = False
) -> tuple[np.ndarray, DeepCache]:
    blocks = []
    h = x
    for i, (kernels, biases) in enumerate(model.convs):
        pre_relu, conv_cache = conv_forward(h, kernels, biases)
        norm_cache = None
        if model.norms and training:
            pre_relu, norm_cache = batchnorm_forward(pre_relu, model.norms[i])
        elif model.norms:
            pre_relu = batchnorm_inference(pre_relu, model.norms[i])
        h, pool_cache = maxpool_forward(np.maximum(pre_relu, 0))
        blocks.append(BlockCache(conv_cache, norm_cache, pre_relu, pool_cache))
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
    norm_grads = []
    for block in reversed(cache.blocks):
        drelu = maxpool_backward(dh, block.pool)
        dpre_relu = drelu * (block.pre_relu > 0)
        if block.norm is not None:
            dpre_relu, dgamma, dbeta = batchnorm_backward(
                dpre_relu, block.norm
            )
            no_grad = np.zeros_like(dgamma)
            norm_grads.append(BatchNorm(dgamma, dbeta, no_grad, no_grad))
        dh, dkernels, dbiases = conv_backward(dpre_relu, block.conv)
        conv_grads.append(ConvParams(dkernels, dbiases))
    conv_grads.reverse()
    norm_grads.reverse()
    return DeepCNN(
        conv_grads, ddense_weights, ddense_biases, tuple(norm_grads)
    )


def deep_accuracy(x: np.ndarray, labels: np.ndarray, model: DeepCNN) -> float:
    correct = 0
    for start in range(0, len(x), 1000):
        probs, _ = deep_forward(x[start:start + 1000], model)
        correct += int(
            (probs.argmax(axis=1) == labels[start:start + 1000]).sum()
        )
    return correct / len(x)


def parameters(model: DeepCNN) -> list[np.ndarray]:
    arrays = [array for block in model.convs for array in block]
    arrays += [array for norm in model.norms for array in norm[:2]]
    return arrays + [model.dense_weights, model.dense_biases]


def train_deep_cnn(
    x: np.ndarray,
    labels: np.ndarray,
    channels: list[int],
    classes: int,
    optimizer: Optimizer,
    epochs: int,
    batch_size: int,
    seed: int,
    batchnorm: bool = False,
    augment: Augment | None = None,
) -> tuple[DeepCNN, list[float]]:
    rng = np.random.default_rng(seed)
    model = init_deep_cnn(channels, x.shape[-1], classes, seed, batchnorm)
    targets = one_hot(labels, classes)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        batch_losses = []
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            inputs = x[batch] if augment is None else augment(x[batch], rng)
            probs, cache = deep_forward(inputs, model, training=True)
            batch_losses.append(cross_entropy(probs, targets[batch]))
            grads = deep_backward(probs, targets[batch], cache, model)
            optimizer.step(parameters(model), parameters(grads))
        history.append(float(np.mean(batch_losses)))
    return model, history


def fold_batchnorm(model: DeepCNN) -> DeepCNN:
    convs = []
    for (kernels, biases), norm in zip(model.convs, model.norms, strict=True):
        factor = norm.gamma / np.sqrt(norm.running_var + EPSILON)
        convs.append(ConvParams(
            kernels * factor[:, None, None, None],
            (biases - norm.running_mean) * factor + norm.beta,
        ))
    return DeepCNN(convs, model.dense_weights, model.dense_biases)


def require_folded(model: DeepCNN) -> None:
    if model.norms:
        raise ValueError("model has batchnorm; call fold_batchnorm first")


def save_model(path: Path, model: DeepCNN) -> None:
    arrays = {"dense_weights": model.dense_weights,
              "dense_biases": model.dense_biases}
    for i, (kernels, biases) in enumerate(model.convs):
        arrays[f"conv{i}_kernels"] = kernels
        arrays[f"conv{i}_biases"] = biases
    for i, norm in enumerate(model.norms):
        for field, array in zip(BatchNorm._fields, norm):
            arrays[f"norm{i}_{field}"] = array
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_model(path: Path) -> DeepCNN:
    data = np.load(path)
    count = sum(1 for key in data.files if key.endswith("_kernels"))
    convs = [
        ConvParams(data[f"conv{i}_kernels"], data[f"conv{i}_biases"])
        for i in range(count)
    ]
    norms = tuple(
        BatchNorm(*(data[f"norm{i}_{field}"] for field in BatchNorm._fields))
        for i in range(count)
        if f"norm{i}_gamma" in data.files
    )
    return DeepCNN(
        convs, data["dense_weights"], data["dense_biases"], norms
    )
