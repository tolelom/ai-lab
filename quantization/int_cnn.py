from typing import NamedTuple

import numpy as np

from numpy_nets.cnn import (
    CNNParams,
    KERNEL,
    conv_forward,
    im2col,
    maxpool_forward,
)
from quantization.int_dense import INT8_MAX, Step, requantize
from quantization.quantize import quantize


class IntCNN(NamedTuple):
    input_scale: float
    conv_weights: np.ndarray
    conv_biases: np.ndarray
    conv_multiplier: np.ndarray
    dense_weights: np.ndarray
    dense_biases: np.ndarray


def build_int_cnn(
    params: CNNParams, x_calibration: np.ndarray, per_channel: bool
) -> IntCNN:
    input_scale = float(np.abs(x_calibration).max() / INT8_MAX)
    conv_out, _ = conv_forward(
        x_calibration, params.kernels, params.conv_biases
    )
    activation_scale = float(np.maximum(conv_out, 0).max() / INT8_MAX)

    out_channels = len(params.kernels)
    kernel_matrix = params.kernels.reshape(out_channels, -1).T
    q_conv, conv_scale = quantize(kernel_matrix, 8, per_channel)
    conv_acc_scale = input_scale * conv_scale
    q_conv_biases = np.round(params.conv_biases / conv_acc_scale)

    q_dense, dense_scale = quantize(params.dense_weights, 8)
    dense_acc_scale = activation_scale * float(dense_scale)
    q_dense_biases = np.round(params.dense_biases / dense_acc_scale)

    return IntCNN(
        input_scale,
        q_conv,
        q_conv_biases.astype(np.int32),
        np.broadcast_to(conv_acc_scale / activation_scale, (out_channels,)),
        q_dense,
        q_dense_biases.astype(np.int32),
    )


def int_cnn_forward(model: IntCNN, x: np.ndarray) -> list[Step]:
    batch, _, height, width = x.shape
    out_h, out_w = height - KERNEL + 1, width - KERNEL + 1
    q_x = requantize(x, 1 / model.input_scale)

    columns = im2col(q_x, KERNEL, KERNEL)
    conv_acc = columns.astype(np.int32) @ model.conv_weights.astype(np.int32)
    conv_acc = conv_acc + model.conv_biases
    activations = np.maximum(requantize(conv_acc, model.conv_multiplier), 0)
    activations = activations.reshape(batch, out_h, out_w, -1)
    pooled, _ = maxpool_forward(activations.transpose(0, 3, 1, 2))

    flat = pooled.reshape(batch, -1)
    dense_acc = flat.astype(np.int32) @ model.dense_weights.astype(np.int32)
    dense_acc = dense_acc + model.dense_biases
    return [
        Step("conv", columns, model.conv_weights, conv_acc),
        Step("dense", flat, model.dense_weights, dense_acc),
    ]


def int_cnn_predict(model: IntCNN, x: np.ndarray) -> np.ndarray:
    predictions = []
    for start in range(0, len(x), 1000):
        steps = int_cnn_forward(model, x[start:start + 1000])
        predictions.append(steps[-1].accumulator.argmax(axis=1))
    return np.concatenate(predictions)
