from pathlib import Path

from quantization.int_dense import build_int_model, int_predict
from mnist.loader import load_images, load_labels
from numpy_nets.dense import DenseParams, accuracy, train
from quantization.quantize import dequantize, quantize

DATA = Path(__file__).resolve().parents[1] / "data" / "mnist"


def fake_quantize(
    params: list[DenseParams], bits: int, per_channel: bool
) -> list[DenseParams]:
    out = []
    for weights, biases in params:
        q, scale = quantize(weights, bits, per_channel)
        out.append(DenseParams(dequantize(q, scale), biases))
    return out


def main() -> None:
    x_train = load_images(DATA / "train-images-idx3-ubyte.gz")
    y_train = load_labels(DATA / "train-labels-idx1-ubyte.gz")
    x_test = load_images(DATA / "t10k-images-idx3-ubyte.gz")
    y_test = load_labels(DATA / "t10k-labels-idx1-ubyte.gz")

    params, _ = train(
        x_train, y_train, [784, 100, 10],
        learning_rate=0.5, epochs=5, batch_size=100, seed=0,
    )
    weight_count = sum(w.size for w, _ in params)
    print(f"float32      test {accuracy(x_test, y_test, params):.4f}"
          f"  weights {weight_count * 4 / 1024:4.0f} KB")
    for bits in (8, 4, 3, 2):
        size = weight_count * bits / 8 / 1024
        row = f"int{bits:<2}"
        for per_channel in (False, True):
            quantized = fake_quantize(params, bits, per_channel)
            label = "per-channel" if per_channel else "per-tensor"
            row += f"  {label} {accuracy(x_test, y_test, quantized):.4f}"
        print(f"{row}  weights {size:4.0f} KB")

    for calibration_size in (1000, 10):
        model = build_int_model(params, x_train[:calibration_size])
        int_accuracy = (int_predict(model, x_test) == y_test).mean()
        print(f"full int8 (calibrated on {calibration_size:>4} images)"
              f"  test {int_accuracy:.4f}")


if __name__ == "__main__":
    main()
