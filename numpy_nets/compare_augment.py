import time

import numpy as np

from mnist.loader import load_image_batch
from numpy_nets.augment import (
    Augment,
    random_rotate,
    random_shift,
    rotate_images,
    shift_images,
)
from numpy_nets.deep_cnn import DeepCNN, deep_forward, train_deep_cnn
from numpy_nets.optimizers import SGD

EPOCHS = 3


def shift_then_rotate(
    images: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    return random_rotate(15)(random_shift(2)(images, rng), rng)


RUNS: list[tuple[str, Augment | None]] = [
    ("none", None),
    ("shift 2", random_shift(2)),
    ("shift 2 + rot 15", shift_then_rotate),
    ("rot 180", random_rotate(180)),
]
TESTS = {
    "clean": lambda x: x,
    "right 2": lambda x: shift_images(x, 0, 2),
    "right 4": lambda x: shift_images(x, 0, 4),
    "diag 2,2": lambda x: shift_images(x, 2, 2),
    "rot 15": lambda x: rotate_images(x, 15.0),
    "rot 30": lambda x: rotate_images(x, 30.0),
}


def predict(model: DeepCNN, x: np.ndarray) -> np.ndarray:
    return np.concatenate([
        deep_forward(x[i:i + 1000], model)[0].argmax(axis=1)
        for i in range(0, len(x), 1000)
    ])


def main() -> None:
    x_train, y_train = load_image_batch("train")
    x_test, y_test = load_image_batch("test")
    print(f"MNIST full, CNN 1-8-16, SGD lr=0.1, {EPOCHS} epochs")
    header = " ".join(f"{name:>8}" for name in TESTS)
    print(f"{'augment':<17} {header} {'6->9':>6} {'9->6':>6} {'sec':>4}")
    for name, augment in RUNS:
        started = time.perf_counter()
        model, _ = train_deep_cnn(
            x_train, y_train, [1, 8, 16], classes=10, optimizer=SGD(0.1),
            epochs=EPOCHS, batch_size=100, seed=0, augment=augment,
        )
        elapsed = time.perf_counter() - started
        scores = []
        for transform in TESTS.values():
            scores.append((predict(model, transform(x_test)) == y_test).mean())
        clean = predict(model, x_test)
        six_as_nine = (clean[y_test == 6] == 9).mean()
        nine_as_six = (clean[y_test == 9] == 6).mean()
        row = " ".join(f"{score:>8.4f}" for score in scores)
        print(f"{name:<17} {row} {six_as_nine:>6.3f} {nine_as_six:>6.3f} "
              f"{elapsed:>4.0f}", flush=True)


if __name__ == "__main__":
    main()
