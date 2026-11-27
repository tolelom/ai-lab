import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from data_paths import MODELS_DIR
from mnist.loader import load_image_batch
from numpy_nets.deep_cnn import ConvParams, DeepCNN
from quantization.int_deep_cnn import build_int_deep_cnn, int_deep_predict
from torch_nets.cnn import TorchCNN
from torch_nets.onnx_export import (
    INPUT_NAME,
    export_onnx,
    onnx_session,
    run_onnx,
)

CHANNELS = [1, 32, 64]


class MnistReader(CalibrationDataReader):
    def __init__(self, images: np.ndarray, batch_size: int) -> None:
        self.batches = iter(
            images[i:i + batch_size].astype(np.float32)
            for i in range(0, len(images), batch_size)
        )

    def get_next(self) -> dict[str, np.ndarray] | None:
        batch = next(self.batches, None)
        return None if batch is None else {INPUT_NAME: batch}


def to_numpy_model(model: TorchCNN) -> DeepCNN:
    convs = [
        ConvParams(
            conv.weight.detach().double().numpy(),
            conv.bias.detach().double().numpy(),
        )
        for conv in model.convs
    ]
    return DeepCNN(
        convs,
        model.dense.weight.detach().double().numpy().T,
        model.dense.bias.detach().double().numpy(),
    )


def measure(path: Path, x_test: np.ndarray, y_test: np.ndarray) -> str:
    session = onnx_session(path)
    x = x_test.astype(np.float32)
    predictions = np.concatenate([
        run_onnx(session, x[i:i + 1000]).argmax(axis=1)
        for i in range(0, len(x), 1000)
    ])
    accuracy = (predictions == y_test).mean()

    for i in range(50):
        run_onnx(session, x[i:i + 1])
    started = time.perf_counter()
    for i in range(1000):
        run_onnx(session, x[i:i + 1])
    single = (time.perf_counter() - started) / 1000

    started = time.perf_counter()
    run_onnx(session, x[:1000])
    batched = (time.perf_counter() - started) / 1000

    size = path.stat().st_size / 1024
    return (f"test {accuracy:.4f}  1 image {single * 1e6:6.1f} us"
            f"  batch-1000 {batched * 1e6:5.1f} us/image  file {size:5.0f} KB")


def main() -> None:
    model = TorchCNN(CHANNELS, image_size=28, classes=10)
    model.load_state_dict(torch.load(MODELS_DIR / "torch_32_64.pt"))
    x_train, _ = load_image_batch("train")
    x_test, y_test = load_image_batch("test")
    calibration = x_train[:1000]

    fp32 = MODELS_DIR / "cnn_fp32.onnx"
    prepared = MODELS_DIR / "cnn_prep.onnx"
    export_onnx(model, fp32, image_size=28)
    quant_pre_process(str(fp32), str(prepared))
    print(f"onnx fp32            {measure(fp32, x_test, y_test)}")

    for per_channel in (False, True):
        label = "per-channel" if per_channel else "per-tensor"
        out = MODELS_DIR / f"cnn_int8_{label}.onnx"
        quantize_static(
            str(prepared), str(out), MnistReader(calibration, 100),
            quant_format=QuantFormat.QDQ, per_channel=per_channel,
            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        )
        print(f"onnx int8 {label:<12}{measure(out, x_test, y_test)}")

    ops = Counter(node.op_type for node in onnx.load(out).graph.node)
    print("int8 graph ops:", dict(ops))

    numpy_model = to_numpy_model(model)
    for per_channel in (False, True):
        int_model = build_int_deep_cnn(numpy_model, calibration, per_channel)
        accuracy = (int_deep_predict(int_model, x_test) == y_test).mean()
        label = "per-channel" if per_channel else "per-tensor"
        print(f"ours int8 {label:<12}test {accuracy:.4f}")


if __name__ == "__main__":
    main()
