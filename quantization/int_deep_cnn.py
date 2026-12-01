from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from numpy_nets.cnn import KERNEL, conv_forward, im2col, maxpool_forward
from numpy_nets.deep_cnn import DeepCNN, require_folded
from quantization.int_dense import INT8_MAX, Step, requantize
from quantization.quantize import quantize


IntMatmul = Callable[[np.ndarray, np.ndarray], np.ndarray]


def numpy_int_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a.astype(np.int32) @ b.astype(np.int32)


class IntConvBlock(NamedTuple):
    weights: np.ndarray
    biases: np.ndarray
    multiplier: np.ndarray
    output_scale: float


class IntDeepCNN(NamedTuple):
    input_scale: float
    blocks: list[IntConvBlock]
    dense_weights: np.ndarray
    dense_biases: np.ndarray


def float_block_outputs(x: np.ndarray, model: DeepCNN) -> list[np.ndarray]:
    outputs = []
    h = x
    for kernels, biases in model.convs:
        conv_out, _ = conv_forward(h, kernels, biases)
        h, _ = maxpool_forward(np.maximum(conv_out, 0))
        outputs.append(h)
    return outputs


def build_int_deep_cnn(
    model: DeepCNN,
    x_calibration: np.ndarray,
    per_channel: bool,
    weight_bits: int = 8,
) -> IntDeepCNN:
    require_folded(model)
    input_scale = float(np.abs(x_calibration).max() / INT8_MAX)
    calibration_outputs = float_block_outputs(x_calibration, model)

    blocks = []
    in_scale = input_scale
    for (kernels, biases), out in zip(model.convs, calibration_outputs):
        out_scale = float(out.max() / INT8_MAX)
        out_channels = len(kernels)
        matrix = kernels.reshape(out_channels, -1).T
        q_weights, w_scale = quantize(matrix, weight_bits, per_channel)
        acc_scale = in_scale * w_scale
        q_biases = np.round(biases / acc_scale).astype(np.int32)
        multiplier = np.broadcast_to(acc_scale / out_scale, (out_channels,))
        blocks.append(IntConvBlock(q_weights, q_biases, multiplier, out_scale))
        in_scale = out_scale

    q_dense, dense_scale = quantize(model.dense_weights, weight_bits)
    dense_acc_scale = in_scale * float(dense_scale)
    q_dense_biases = np.round(model.dense_biases / dense_acc_scale)
    return IntDeepCNN(
        input_scale, blocks, q_dense, q_dense_biases.astype(np.int32)
    )


def int_deep_forward(
    model: IntDeepCNN, x: np.ndarray, matmul: IntMatmul = numpy_int_matmul
) -> tuple[list[Step], list[np.ndarray]]:
    q = requantize(x, 1 / model.input_scale)
    steps = []
    block_outputs = []
    for i, block in enumerate(model.blocks):
        batch, _, height, width = q.shape
        out_h, out_w = height - KERNEL + 1, width - KERNEL + 1
        columns = im2col(q, KERNEL, KERNEL)
        acc = matmul(columns, block.weights)
        acc = acc + block.biases
        steps.append(Step(f"conv{i}", columns, block.weights, acc))
        activations = np.maximum(requantize(acc, block.multiplier), 0)
        activations = activations.reshape(batch, out_h, out_w, -1)
        q, _ = maxpool_forward(activations.transpose(0, 3, 1, 2))
        block_outputs.append(q)

    flat = q.reshape(len(x), -1)
    acc = matmul(flat, model.dense_weights)
    acc = acc + model.dense_biases
    steps.append(Step("dense", flat, model.dense_weights, acc))
    return steps, block_outputs


def int_deep_predict(
    model: IntDeepCNN, x: np.ndarray, matmul: IntMatmul = numpy_int_matmul
) -> np.ndarray:
    predictions = []
    for start in range(0, len(x), 1000):
        steps, _ = int_deep_forward(model, x[start:start + 1000], matmul)
        predictions.append(steps[-1].accumulator.argmax(axis=1))
    return np.concatenate(predictions)


def block_errors(
    model: DeepCNN, int_model: IntDeepCNN, x: np.ndarray
) -> list[float]:
    float_outputs = float_block_outputs(x, model)
    _, int_outputs = int_deep_forward(int_model, x)
    errors = []
    for f, q, block in zip(float_outputs, int_outputs, int_model.blocks):
        restored = q.astype(np.float64) * block.output_scale
        errors.append(float(np.linalg.norm(restored - f) / np.linalg.norm(f)))
    return errors
