from typing import NamedTuple

import numpy as np

from numpy_nets.dense import DenseParams, forward
from quantization.quantize import quantize

INT8_MAX = 127


class IntLayer(NamedTuple):
    weights: np.ndarray
    biases: np.ndarray
    multiplier: float
    table: np.ndarray | None


class IntModel(NamedTuple):
    input_scale: float
    layers: list[IntLayer]


class Step(NamedTuple):
    name: str
    inputs: np.ndarray
    weights: np.ndarray
    accumulator: np.ndarray


def requantize(
    acc: np.ndarray, multiplier: float | np.ndarray
) -> np.ndarray:
    scaled = np.round(acc * multiplier)
    return np.clip(scaled, -INT8_MAX, INT8_MAX).astype(np.int8)


def sigmoid_table(z_scale: float) -> np.ndarray:
    z = np.arange(-INT8_MAX, INT8_MAX + 1) * z_scale
    h = 1 / (1 + np.exp(-z))
    return np.round(h * INT8_MAX).astype(np.int8)


def build_int_model(
    params: list[DenseParams], x_calibration: np.ndarray
) -> IntModel:
    activations = forward(x_calibration, params, output="sigmoid")
    input_scale = np.abs(x_calibration).max() / INT8_MAX
    hidden_scale = 1 / INT8_MAX

    layers = []
    in_scale = input_scale
    for i, (weights, biases) in enumerate(params):
        q_weights, w_scale = quantize(weights, bits=8)
        acc_scale = in_scale * float(w_scale)
        q_biases = np.round(biases / acc_scale).astype(np.int32)
        is_last = i == len(params) - 1
        if is_last:
            layers.append(IntLayer(q_weights, q_biases, 1.0, None))
            break
        z = activations[i] @ weights + biases
        z_scale = np.abs(z).max() / INT8_MAX
        layers.append(
            IntLayer(
                q_weights, q_biases, acc_scale / z_scale,
                sigmoid_table(z_scale),
            )
        )
        in_scale = hidden_scale
    return IntModel(float(input_scale), layers)


def int_forward(model: IntModel, x: np.ndarray) -> list[Step]:
    q = requantize(x, 1 / model.input_scale)
    trace = []
    for i, layer in enumerate(model.layers):
        acc = q.astype(np.int32) @ layer.weights.astype(np.int32)
        acc = acc + layer.biases
        trace.append(Step(f"layer{i}", q, layer.weights, acc))
        if layer.table is not None:
            z = requantize(acc, layer.multiplier)
            q = layer.table[z.astype(np.int32) + INT8_MAX]
    return trace


def int_predict(model: IntModel, x: np.ndarray) -> np.ndarray:
    return int_forward(model, x)[-1].accumulator.argmax(axis=1)
