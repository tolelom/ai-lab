import math
from collections.abc import Callable
from typing import NamedTuple

Activation = Callable[[float], float]


class Layer(NamedTuple):
    weights: list[list[float]]
    biases: list[float]


def step(z: float) -> float:
    return 1 if z > 0 else 0


def sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z))


def layer_forward(
    inputs: list[float], layer: Layer, activation: Activation
) -> list[float]:
    outputs = []
    for weights, bias in zip(layer.weights, layer.biases):
        z = sum(w * x for w, x in zip(weights, inputs)) + bias
        outputs.append(activation(z))
    return outputs


def forward(
    inputs: list[float], layers: list[Layer], activation: Activation
) -> list[float]:
    values = inputs
    for layer in layers:
        values = layer_forward(values, layer, activation)
    return values
