import time
from pathlib import Path

import numpy as np

from mnist.loader import load_images, load_labels
from numpy_nets.moe import moe_accuracy, moe_forward, train_moe

DATA = Path(__file__).resolve().parents[1] / "data" / "mnist"
EXPERTS = 4
HIDDEN = 32


def main() -> None:
    x_train = load_images(DATA / "train-images-idx3-ubyte.gz")
    y_train = load_labels(DATA / "train-labels-idx1-ubyte.gz")
    x_test = load_images(DATA / "t10k-images-idx3-ubyte.gz")
    y_test = load_labels(DATA / "t10k-labels-idx1-ubyte.gz")

    for weight in (0.0, 0.01):
        started = time.perf_counter()
        model, _ = train_moe(
            x_train, y_train, experts=EXPERTS, hidden=HIDDEN, classes=10,
            learning_rate=0.1, epochs=5, batch_size=100,
            balance_weight=weight, seed=0,
        )
        elapsed = time.perf_counter() - started
        _, cache = moe_forward(x_test, model)
        usage = np.bincount(cache.chosen, minlength=EXPERTS) / len(x_test)

        print(f"== balance weight {weight} ({elapsed:.0f}s) ==")
        print(f"test accuracy {moe_accuracy(x_test, y_test, model):.4f}")
        print("expert usage  " + "  ".join(f"{u:.2f}" for u in usage))
        print("digit -> share of test images sent to each expert")
        for digit in range(10):
            rows = cache.chosen[y_test == digit]
            share = np.bincount(rows, minlength=EXPERTS) / len(rows)
            print(f"  {digit}: " + "  ".join(f"{s:.2f}" for s in share))


if __name__ == "__main__":
    main()
