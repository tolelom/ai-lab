import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from torch_nets.onnx_export import INPUT_NAME, OUTPUT_NAME, export_onnx

LEVELS = {
    "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
}


def conv_bn_model() -> nn.Module:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(1, 8, 3), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(8 * 13 * 13, 10),
    )
    norm = model[1]
    with torch.no_grad():
        norm.running_mean.uniform_(-1, 1)
        norm.running_var.uniform_(0.5, 2)
        norm.weight.uniform_(0.5, 1.5)
        norm.bias.uniform_(-0.5, 0.5)
    return model.eval()


def op_counts(path: Path) -> str:
    counts = Counter(node.op_type for node in onnx.load(path).graph.node)
    return ", ".join(f"{op}x{n}" for op, n in sorted(counts.items()))


def optimized_copy(source: Path, target: Path, level: str) -> np.ndarray:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = LEVELS[level]
    options.optimized_model_filepath = str(target)
    session = ort.InferenceSession(
        str(source), options, providers=["CPUExecutionProvider"]
    )
    x = np.random.default_rng(0).normal(size=(4, 1, 28, 28))
    return session.run([OUTPUT_NAME], {INPUT_NAME: x.astype(np.float32)})[0]


def main() -> None:
    model = conv_bn_model()
    x = np.random.default_rng(0).normal(size=(4, 1, 28, 28))
    expected = model(torch.from_numpy(x).float()).detach().numpy()
    with tempfile.TemporaryDirectory() as tmp:
        for optimize in (True, False):
            exported = Path(tmp) / f"export_{optimize}.onnx"
            export_onnx(model, exported, image_size=28, optimize=optimize)
            print(f"\nexport optimize={optimize}: {op_counts(exported)}")
            for level in LEVELS:
                target = Path(tmp) / f"{optimize}_{level}.onnx"
                out = optimized_copy(exported, target, level)
                diff = np.abs(out - expected).max()
                print(f"  ORT {level:<9}: {op_counts(target)}  "
                      f"(max diff vs torch {diff:.1e})")


if __name__ == "__main__":
    main()
