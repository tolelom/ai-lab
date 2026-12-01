import time
from collections.abc import Callable

import numpy as np
import onnxruntime as ort
import torch

from data_paths import MODELS_DIR
from kernels.native import unsigned_matmul
from mnist.loader import load_image_batch
from numpy_nets.deep_cnn import deep_forward
from quantization.int_deep_cnn import (
    build_int_deep_cnn,
    int_deep_predict,
    numpy_int_matmul,
)
from torch_nets.cnn import TorchCNN
from torch_nets.deploy_mnist import CHANNELS, to_numpy_model
from torch_nets.onnx_export import INPUT_NAME, OUTPUT_NAME

BATCH = 1000


def single_thread_session(name: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(
        str(MODELS_DIR / name), options, providers=["CPUExecutionProvider"]
    )


def batched(predict: Callable[[np.ndarray], np.ndarray], x: np.ndarray
            ) -> tuple[np.ndarray, float]:
    predict(x[:BATCH])
    started = time.perf_counter()
    predictions = np.concatenate([
        predict(x[i:i + BATCH]) for i in range(0, len(x), BATCH)
    ])
    return predictions, (time.perf_counter() - started) / len(x)


class TimedMatmul:
    def __init__(self, matmul: Callable[[np.ndarray, np.ndarray], np.ndarray]
                 ) -> None:
        self.matmul = matmul
        self.seconds = 0.0

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        started = time.perf_counter()
        out = self.matmul(a, b)
        self.seconds += time.perf_counter() - started
        return out


def main() -> None:
    torch_model = TorchCNN(CHANNELS, image_size=28, classes=10)
    torch_model.load_state_dict(torch.load(MODELS_DIR / "torch_32_64.pt"))
    model = to_numpy_model(torch_model)
    x_train, _ = load_image_batch("train")
    x_test, y_test = load_image_batch("test")
    int_model = build_int_deep_cnn(model, x_train[:1000], per_channel=True)
    x32 = x_test.astype(np.float32)

    timers = {
        "numpy int8": TimedMatmul(numpy_int_matmul),
        "vnni int8": TimedMatmul(unsigned_matmul),
    }
    fp32_session = single_thread_session("cnn_fp32.onnx")
    int8_session = single_thread_session("cnn_int8_per-channel.onnx")
    rows: list[tuple[str, Callable[[np.ndarray], np.ndarray], np.ndarray]] = [
        ("numpy float64",
         lambda x: deep_forward(x, model)[0].argmax(axis=1), x_test),
        ("numpy int8",
         lambda x: int_deep_predict(int_model, x, timers["numpy int8"]),
         x_test),
        ("vnni int8",
         lambda x: int_deep_predict(int_model, x, timers["vnni int8"]),
         x_test),
        ("ORT fp32",
         lambda x: fp32_session.run([OUTPUT_NAME], {INPUT_NAME: x})[0]
         .argmax(axis=1), x32),
        ("ORT int8",
         lambda x: int8_session.run([OUTPUT_NAME], {INPUT_NAME: x})[0]
         .argmax(axis=1), x32),
    ]
    print(f"MNIST test 10000, CNN {CHANNELS}, single thread, batch {BATCH}")
    print(f"{'path':<14} {'accuracy':>8} {'us/image':>9} {'matmul share':>13}")
    for name, predict, x in rows:
        for timer in timers.values():
            timer.seconds = 0.0
        predictions, per_image = batched(predict, x)
        share = ""
        if name in timers:
            share = f"{timers[name].seconds / (per_image * len(x)):.0%}"
        accuracy = (predictions == y_test).mean()
        print(f"{name:<14} {accuracy:>8.4f} {per_image * 1e6:>9.1f} "
              f"{share:>13}", flush=True)


if __name__ == "__main__":
    main()
