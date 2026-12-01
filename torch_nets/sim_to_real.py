import copy
import time

import numpy as np
import torch
from torch.nn import functional as F

from mnist.loader import load_image_batch
from mnist.synthetic_digits import (
    FILLED,
    PLAIN,
    RANDOMIZED,
    Style,
    synthetic_batch,
)
from torch_nets.cnn import TorchCNN

SYNTHETIC_COUNT = 60000
REAL_FEW = (100, 1000)
BATCH = 100


def fit(
    model: TorchCNN, x: np.ndarray, y: np.ndarray, epochs: int,
    learning_rate: float, seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    inputs = torch.from_numpy(x).float()
    targets = torch.from_numpy(y).long()
    model.train()
    for _ in range(epochs):
        order = torch.from_numpy(rng.permutation(len(x)))
        for start in range(0, len(x), BATCH):
            batch = order[start:start + BATCH]
            optimizer.zero_grad()
            F.cross_entropy(model(inputs[batch]), targets[batch]).backward()
            optimizer.step()


@torch.no_grad()
def accuracy(model: TorchCNN, x: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    predictions = np.concatenate([
        model(torch.from_numpy(x[i:i + 1000]).float()).argmax(1).numpy()
        for i in range(0, len(x), 1000)
    ])
    return float((predictions == y).mean())


def new_model() -> TorchCNN:
    torch.manual_seed(0)
    return TorchCNN([1, 32, 64], image_size=28, classes=10)


def main() -> None:
    x_train, y_train = load_image_batch("train")
    x_test, y_test = load_image_batch("test")
    held_out = synthetic_batch(2000, RANDOMIZED, seed=99)

    synthetic: dict[str, Style] = {
        "synthetic plain": PLAIN,
        "synthetic randomized": RANDOMIZED,
        "synthetic randomized, filled": FILLED,
    }
    print(f"test on real MNIST 10000; synthetic sets have "
          f"{SYNTHETIC_COUNT} images, 3 epochs")
    print(f"{'trained on':<40} {'real test':>9} {'synthetic test':>15} "
          f"{'sec':>4}")

    def report(name: str, model: TorchCNN, started: float) -> None:
        print(f"{name:<40} {accuracy(model, x_test, y_test):>9.4f} "
              f"{accuracy(model, *held_out):>15.4f} "
              f"{time.perf_counter() - started:>4.0f}", flush=True)

    randomized_model = None
    for seed, (name, style) in enumerate(synthetic.items(), start=1):
        started = time.perf_counter()
        x, y = synthetic_batch(SYNTHETIC_COUNT, style, seed)
        model = new_model()
        fit(model, x, y, 3, 1e-3, seed)
        report(name, model, started)
        if style is RANDOMIZED:
            randomized_model = model

    for count in REAL_FEW:
        x_few, y_few = x_train[:count], y_train[:count]
        epochs = 30 * 1000 // count
        started = time.perf_counter()
        model = new_model()
        fit(model, x_few, y_few, epochs, 1e-3, 0)
        report(f"real {count} only", model, started)

        started = time.perf_counter()
        tuned = copy.deepcopy(randomized_model)
        fit(tuned, x_few, y_few, epochs, 1e-3, 0)
        report(f"synthetic randomized -> real {count}", tuned, started)

    started = time.perf_counter()
    model = new_model()
    fit(model, x_train, y_train, 3, 1e-3, 0)
    report("real 60000 (upper bound)", model, started)


if __name__ == "__main__":
    main()
