import random

from basics.backprop import network_gradient
from basics.gradient import descend, gradient_descent
from basics.loss import mean_squared_error
from basics.network import Layer, forward, sigmoid

XOR_INPUTS = [(0, 0), (0, 1), (1, 0), (1, 1)]
XOR_TARGETS = [0, 1, 1, 0]
XOR_SIZES = [2, 2, 1]


def layers_from_params(params: list[float], sizes: list[int]) -> list[Layer]:
    layers = []
    start = 0
    for n_in, n_out in zip(sizes, sizes[1:]):
        weights = []
        for _ in range(n_out):
            weights.append(params[start:start + n_in])
            start += n_in
        biases = params[start:start + n_out]
        start += n_out
        layers.append(Layer(weights, biases))
    if start != len(params):
        raise ValueError(f"expected {start} params, got {len(params)}")
    return layers


def params_from_layers(layers: list[Layer]) -> list[float]:
    params = []
    for layer in layers:
        for row in layer.weights:
            params.extend(row)
        params.extend(layer.biases)
    return params


def random_params(count: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.uniform(-1, 1) for _ in range(count)]


def xor_loss(params: list[float], sizes: list[int] = XOR_SIZES) -> float:
    layers = layers_from_params(params, sizes)
    outputs = [forward(list(x), layers, sigmoid)[0] for x in XOR_INPUTS]
    return mean_squared_error(outputs, XOR_TARGETS)


def xor_gradient(
    params: list[float], sizes: list[int] = XOR_SIZES
) -> list[float]:
    layers = layers_from_params(params, sizes)
    total = [0.0] * len(params)
    for x, t in zip(XOR_INPUTS, XOR_TARGETS):
        grad = params_from_layers(network_gradient(list(x), [t], layers))
        total = [a + g for a, g in zip(total, grad)]
    return [g / len(XOR_INPUTS) for g in total]


def train_xor(
    init: list[float],
    learning_rate: float,
    steps: int,
    use_backprop: bool = False,
) -> list[float]:
    if use_backprop:
        return descend(xor_gradient, init, learning_rate, steps)
    return gradient_descent(xor_loss, init, learning_rate, steps)
