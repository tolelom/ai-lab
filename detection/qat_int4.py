import copy
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from data_paths import MODELS_DIR
from detection.augment import random_scene_shift
from detection.evaluate import summarize
from detection.evaluation import nms
from detection.grid import GridDetector, decode
from detection.qat import enable_qat, finish_qat, fold_detector
from detection.quantize import onnx_logits, relative_error
from detection.train import fit, make_scenes, train
from torch_nets.deploy_mnist import MnistReader
from torch_nets.onnx_export import export_onnx

BASE = MODELS_DIR / "grid_detector_bn.pt"
QAT_EPOCHS = 3
QAT_LEARNING_RATE = 1e-4


def base_model(scenes: list) -> GridDetector:
    model = GridDetector(batchnorm=True)
    if BASE.exists():
        model.load_state_dict(torch.load(BASE))
    else:
        model = train(
            scenes, 10, 64, 0, "giou", 5.0, True, random_scene_shift(16)
        )
        torch.save(model.state_dict(), BASE)
    return model.eval()


def int4_logits(
    model: GridDetector, name: str, per_channel: bool,
    calibration: np.ndarray, images: np.ndarray,
) -> np.ndarray:
    fp32 = MODELS_DIR / f"{name}_fp32.onnx"
    prepared = MODELS_DIR / f"{name}_prep.onnx"
    out = MODELS_DIR / f"{name}_int4.onnx"
    export_onnx(model, fp32, image_size=64)
    quant_pre_process(str(fp32), str(prepared))
    quantize_static(
        str(prepared), str(out), MnistReader(calibration, 100),
        quant_format=QuantFormat.QDQ, per_channel=per_channel,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt4,
    )
    return onnx_logits(out, images)


def torch_logits(model: GridDetector, images: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(images)).numpy()


def report(name: str, logits: np.ndarray, truth: list) -> None:
    detections = [
        nms(decode(torch.from_numpy(scene), 0.01), 0.5) for scene in logits
    ]
    summarize(name, detections, truth)


def main() -> None:
    train_scenes = make_scenes("train", 20000, seed=0)
    test = make_scenes("test", 2000, seed=1)
    truth = [(boxes, classes) for _, boxes, classes in test]
    images = np.stack([s[0] for s in test])[:, None].astype(np.float32)
    calibration = np.stack(
        [s[0] for s in make_scenes("train", 500, seed=7)]
    )[:, None]

    folded = fold_detector(base_model(train_scenes))
    report("fp32 folded", torch_logits(folded, images), truth)
    for per_channel in (False, True):
        scope = "per-channel" if per_channel else "per-tensor"
        ptq = int4_logits(
            folded, f"det_ptq_{scope}", per_channel, calibration, images
        )
        report(f"PTQ int4 {scope}", ptq, truth)

        tuned = copy.deepcopy(folded)
        enable_qat(tuned, bits=4, per_channel=per_channel)
        fit(
            tuned, train_scenes, QAT_EPOCHS, 64, 0, QAT_LEARNING_RATE,
            "giou", 5.0, random_scene_shift(16),
        )
        simulated = torch_logits(tuned, images)
        finish_qat(tuned)
        qat = int4_logits(
            tuned, f"det_qat_{scope}", per_channel, calibration, images
        )
        report(f"QAT int4 {scope}", qat, truth)
        print(f"  ORT int4 vs QAT forward: relative logit error "
              f"{relative_error(qat, simulated):.4f}")


if __name__ == "__main__":
    main()
