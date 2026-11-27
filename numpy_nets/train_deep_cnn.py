import argparse
import time
from pathlib import Path

import numpy as np

from numpy_nets.deep_cnn import (
    ConvParams,
    DeepCNN,
    deep_accuracy,
    train_deep_cnn,
)
from mnist.loader import load_images, load_labels

DATA = Path(__file__).resolve().parents[1] / "data" / "mnist"


def load(prefix: str) -> tuple[np.ndarray, np.ndarray]:
    images = load_images(DATA / f"{prefix}-images-idx3-ubyte.gz")
    labels = load_labels(DATA / f"{prefix}-labels-idx1-ubyte.gz")
    return images.reshape(-1, 1, 28, 28), labels


def save_model(path: Path, model: DeepCNN) -> None:
    arrays = {"dense_weights": model.dense_weights,
              "dense_biases": model.dense_biases}
    for i, (kernels, biases) in enumerate(model.convs):
        arrays[f"conv{i}_kernels"] = kernels
        arrays[f"conv{i}_biases"] = biases
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_model(path: Path) -> DeepCNN:
    data = np.load(path)
    count = sum(1 for key in data.files if key.endswith("_kernels"))
    convs = [
        ConvParams(data[f"conv{i}_kernels"], data[f"conv{i}_biases"])
        for i in range(count)
    ]
    return DeepCNN(convs, data["dense_weights"], data["dense_biases"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", default="1,32,64")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    channels = [int(c) for c in args.channels.split(",")]

    x_train, y_train = load("train")
    x_test, y_test = load("t10k")

    started = time.perf_counter()
    model, history = train_deep_cnn(
        x_train, y_train, channels, classes=10,
        learning_rate=args.lr, epochs=args.epochs,
        batch_size=args.batch, seed=args.seed,
    )
    elapsed = time.perf_counter() - started

    for epoch, loss in enumerate(history, start=1):
        print(f"epoch {epoch}: train loss {loss:.4f}")
    weights = sum(a.size for block in model.convs for a in block)
    weights += model.dense_weights.size + model.dense_biases.size
    print(f"params         {weights:,}")
    print(f"train accuracy {deep_accuracy(x_train, y_train, model):.4f}")
    print(f"test accuracy  {deep_accuracy(x_test, y_test, model):.4f}")
    print(f"training time  {elapsed:.1f}s")
    if args.save:
        save_model(args.save, model)


if __name__ == "__main__":
    main()
