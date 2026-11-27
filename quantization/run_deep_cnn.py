import argparse
from pathlib import Path

from mnist.loader import load_image_batch
from numpy_nets.deep_cnn import deep_accuracy
from numpy_nets.deep_cnn import load_model
from quantization.int_deep_cnn import (
    block_errors,
    build_int_deep_cnn,
    int_deep_predict,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()

    model = load_model(args.model)
    x_train, _ = load_image_batch("train")
    x_test, y_test = load_image_batch("test")
    calibration = x_train[:1000]

    print(f"float                         test "
          f"{deep_accuracy(x_test, y_test, model):.4f}")
    for bits in (8, 4, 3):
        for per_channel in (False, True):
            int_model = build_int_deep_cnn(
                model, calibration, per_channel, weight_bits=bits
            )
            accuracy = (int_deep_predict(int_model, x_test) == y_test).mean()
            errors = block_errors(model, int_model, x_test[:1000])
            label = "per-channel" if per_channel else "per-tensor "
            error_text = "  ".join(f"{e:.4f}" for e in errors)
            print(f"weights int{bits} {label}  test {accuracy:.4f}"
                  f"  block errors {error_text}")


if __name__ == "__main__":
    main()
