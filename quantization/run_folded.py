import numpy as np

from mnist.loader import load_image_batch
from numpy_nets.deep_cnn import (
    DeepCNN,
    deep_accuracy,
    deep_forward,
    fold_batchnorm,
    train_deep_cnn,
)
from numpy_nets.optimizers import SGD
from quantization.int_deep_cnn import build_int_deep_cnn, int_deep_predict

CHANNELS = [1, 8, 16]
EPOCHS = 3


def channel_spread(model: DeepCNN) -> list[float]:
    spreads = []
    for kernels, _ in model.convs:
        per_channel = np.abs(kernels).reshape(len(kernels), -1).max(axis=1)
        spreads.append(float(per_channel.max() / per_channel.min()))
    return spreads


def int8_accuracy(
    model: DeepCNN, calibration: np.ndarray, x: np.ndarray,
    labels: np.ndarray, per_channel: bool,
) -> float:
    int_model = build_int_deep_cnn(model, calibration, per_channel)
    return float((int_deep_predict(int_model, x) == labels).mean())


def main() -> None:
    x_train, y_train = load_image_batch("train")
    x_test, y_test = load_image_batch("test")
    calibration = x_train[:500]

    models = {}
    for batchnorm in (False, True):
        model, _ = train_deep_cnn(
            x_train, y_train, CHANNELS, classes=10, optimizer=SGD(0.1),
            epochs=EPOCHS, batch_size=100, seed=0, batchnorm=batchnorm,
        )
        models[batchnorm] = model

    bn_model = models[True]
    folded = fold_batchnorm(bn_model)
    with_bn, _ = deep_forward(x_test[:1000], bn_model)
    without_bn, _ = deep_forward(x_test[:1000], folded)
    print(f"fold check: max |probs diff| = "
          f"{np.abs(with_bn - without_bn).max():.2e}")

    print(f"\nMNIST full, CNN {CHANNELS}, SGD lr=0.1, {EPOCHS} epochs")
    print(f"{'model':<14} {'float':>7} {'int8 tensor':>12} "
          f"{'int8 channel':>13} {'channel spread':>16}")
    rows = [("plain", models[False]), ("BN folded", folded)]
    for name, model in rows:
        float_acc = deep_accuracy(x_test, y_test, model)
        tensor_acc = int8_accuracy(model, calibration, x_test, y_test, False)
        channel_acc = int8_accuracy(model, calibration, x_test, y_test, True)
        spread = " / ".join(f"{s:.1f}" for s in channel_spread(model))
        print(f"{name:<14} {float_acc:>7.4f} {tensor_acc:>12.4f} "
              f"{channel_acc:>13.4f} {spread:>16}", flush=True)


if __name__ == "__main__":
    main()
