from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from detection.boxes import iou_matrix
from detection.evaluation import nms
from torch_nets.deploy_mnist import MnistReader
from torch_nets.onnx_export import export_onnx, onnx_session, run_onnx
from detection.evaluate import summarize
from detection.grid import GridDetector, decode
from detection.train import make_scenes

MODELS = Path(__file__).resolve().parents[1] / "data" / "models"
GROUPS = {"objectness": slice(0, 1), "box": slice(1, 5), "class": slice(5, 15)}


def onnx_logits(path: Path, images: np.ndarray) -> np.ndarray:
    session = onnx_session(path)
    return np.concatenate([
        run_onnx(session, images[i:i + 500])
        for i in range(0, len(images), 500)
    ])


def relative_error(values: np.ndarray, reference: np.ndarray) -> float:
    return float(
        np.linalg.norm(values - reference) / np.linalg.norm(reference)
    )


def box_agreement(reference: np.ndarray, other: np.ndarray) -> float:
    ious = []
    for ref_logits, other_logits in zip(reference, other):
        ref = nms(decode(torch.from_numpy(ref_logits), 0.5), 0.5)
        found = nms(decode(torch.from_numpy(other_logits), 0.5), 0.5)
        if not ref or not found:
            continue
        overlaps = iou_matrix(
            np.stack([d.box for d in ref]), np.stack([d.box for d in found])
        )
        ious.extend(overlaps.max(axis=1))
    return float(np.mean(ious))


def main() -> None:
    model = GridDetector()
    model.load_state_dict(torch.load(MODELS / "grid_detector.pt"))
    test = make_scenes("t10k", 2000, seed=1)
    truth = [(boxes, classes) for _, boxes, classes in test]
    images = np.stack([s[0] for s in test])[:, None].astype(np.float32)
    calibration = np.stack(
        [s[0] for s in make_scenes("train", 500, seed=7)]
    )[:, None]

    fp32 = MODELS / "detector_fp32.onnx"
    prepared = MODELS / "detector_prep.onnx"
    export_onnx(model, fp32, image_size=64)
    quant_pre_process(str(fp32), str(prepared))
    reference = onnx_logits(fp32, images)

    variants = {"fp32": reference}
    for weight_type in (QuantType.QInt8, QuantType.QInt4):
        for per_channel in (False, True):
            bits = "int8" if weight_type == QuantType.QInt8 else "int4"
            scope = "per-channel" if per_channel else "per-tensor"
            out = MODELS / f"detector_{bits}_{scope}.onnx"
            quantize_static(
                str(prepared), str(out), MnistReader(calibration, 100),
                quant_format=QuantFormat.QDQ, per_channel=per_channel,
                activation_type=QuantType.QUInt8, weight_type=weight_type,
            )
            variants[f"w-{bits} {scope}"] = onnx_logits(out, images)

    for name, logits in variants.items():
        detections = [
            nms(decode(torch.from_numpy(scene), 0.01), 0.5)
            for scene in logits
        ]
        summarize(name, detections, truth)

    print("relative logit error vs fp32 / mean IoU of boxes vs fp32 boxes")
    for name, logits in variants.items():
        if name == "fp32":
            continue
        errors = "  ".join(
            f"{group} {relative_error(logits[:, s], reference[:, s]):.4f}"
            for group, s in GROUPS.items()
        )
        agreement = box_agreement(reference, logits)
        print(f"{name:<22} {errors}  box IoU {agreement:.4f}")


if __name__ == "__main__":
    main()
