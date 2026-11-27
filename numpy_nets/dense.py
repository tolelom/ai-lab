from typing import Literal, NamedTuple

import numpy as np


class DenseParams(NamedTuple):
    weights: np.ndarray
    biases: np.ndarray


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def softmax(z: np.ndarray) -> np.ndarray:
    shifted = np.exp(z - z.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def one_hot(labels: np.ndarray, classes: int) -> np.ndarray:
    return np.eye(classes)[labels]


def cross_entropy(probs: np.ndarray, targets: np.ndarray) -> float:
    return float(-np.sum(targets * np.log(probs + 1e-12)) / len(probs))


def init_params(
    sizes: list[int],
    seed: int,
    init: Literal["xavier", "uniform"] = "xavier",
) -> list[DenseParams]:
    rng = np.random.default_rng(seed)
    params = []
    for n_in, n_out in zip(sizes, sizes[1:]):
        if init == "xavier":
            weights = rng.normal(size=(n_in, n_out)) * np.sqrt(1 / n_in)
        else:
            weights = rng.uniform(-1, 1, size=(n_in, n_out))
        params.append(DenseParams(weights, np.zeros(n_out)))
    return params


def forward(
    x: np.ndarray,
    params: list[DenseParams],
    output: Literal["softmax", "sigmoid"] = "softmax",
) -> list[np.ndarray]:
    activations = [x]
    for i, (weights, biases) in enumerate(params):
        z = activations[-1] @ weights + biases
        is_last = i == len(params) - 1
        if is_last and output == "softmax":
            activations.append(softmax(z))
        else:
            activations.append(sigmoid(z))
    return activations


def backward(
    params: list[DenseParams],
    activations: list[np.ndarray],
    targets: np.ndarray,
) -> list[DenseParams]:
    probs = activations[-1]
    dloss_dz = (probs - targets) / len(probs)

    grads = []
    for (weights, _), layer_inputs in zip(
        reversed(params), reversed(activations[:-1])
    ):
        grads.append(
            DenseParams(layer_inputs.T @ dloss_dz, dloss_dz.sum(axis=0))
        )
        dloss_dinputs = dloss_dz @ weights.T
        dloss_dz = dloss_dinputs * layer_inputs * (1 - layer_inputs)
    grads.reverse()
    return grads


def accuracy(
    x: np.ndarray, labels: np.ndarray, params: list[DenseParams]
) -> float:
    predictions = forward(x, params)[-1].argmax(axis=1)
    return float((predictions == labels).mean())


def train(
    x: np.ndarray,
    labels: np.ndarray,
    sizes: list[int],
    learning_rate: float,
    epochs: int,
    batch_size: int,
    seed: int,
    init: Literal["xavier", "uniform"] = "xavier",
) -> tuple[list[DenseParams], list[float]]:
    rng = np.random.default_rng(seed)
    params = init_params(sizes, seed, init)
    targets = one_hot(labels, sizes[-1])
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        batch_losses = []
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            activations = forward(x[batch], params)
            batch_losses.append(cross_entropy(activations[-1], targets[batch]))
            grads = backward(params, activations, targets[batch])
            params = [
                DenseParams(w - learning_rate * gw, b - learning_rate * gb)
                for (w, b), (gw, gb) in zip(params, grads)
            ]
        history.append(float(np.mean(batch_losses)))
    return params, history
