import time
from collections.abc import Callable

import numpy as np

from mnist.loader import load_image_batch
from numpy_nets.deep_cnn import deep_accuracy, train_deep_cnn
from numpy_nets.optimizers import SGD, Adam, Momentum, Optimizer

CURVATURE = np.array([1.0, 100.0])
VALLEY_STEPS = 1000
TRAIN_SIZE = 6000
TEST_SIZE = 2000
EPOCHS = 5


def valley_loss(point: np.ndarray) -> float:
    return float(0.5 * np.sum(CURVATURE * point**2))


def run_valley(optimizer: Optimizer) -> tuple[int | None, int, float]:
    point = np.array([-4.0, 1.0])
    reached = None
    flips = 0
    for t in range(1, VALLEY_STEPS + 1):
        before = point[1]
        optimizer.step([point], [CURVATURE * point])
        if t <= 50 and np.sign(before) != np.sign(point[1]):
            flips += 1
        if reached is None and valley_loss(point) < 1e-4:
            reached = t
    return reached, flips, valley_loss(point)


def compare_valley() -> None:
    runs: list[tuple[str, Optimizer]] = [
        ("SGD lr=0.019", SGD(0.019)),
        ("SGD lr=0.021", SGD(0.021)),
        ("Momentum lr=0.019", Momentum(0.019)),
        ("Adam lr=0.1", Adam(0.1)),
    ]
    print("valley: f = 0.5 * (x^2 + 100 y^2), start (-4, 1)")
    print(f"{'optimizer':<18} {'steps to f<1e-4':>16} {'y flips/50':>11} "
          f"{'final f':>10}")
    for name, optimizer in runs:
        reached, flips, final = run_valley(optimizer)
        steps = str(reached) if reached else f">{VALLEY_STEPS}"
        print(f"{name:<18} {steps:>16} {flips:>11} {final:>10.2e}")


def compare_mnist() -> None:
    x_train, y_train = load_image_batch("train")
    x_test, y_test = load_image_batch("test")
    x_train, y_train = x_train[:TRAIN_SIZE], y_train[:TRAIN_SIZE]
    x_test, y_test = x_test[:TEST_SIZE], y_test[:TEST_SIZE]
    runs: list[tuple[str, Callable[[], Optimizer]]] = [
        ("SGD lr=0.1", lambda: SGD(0.1)),
        ("Momentum lr=0.01", lambda: Momentum(0.01)),
        ("Momentum lr=0.1", lambda: Momentum(0.1)),
        ("Adam lr=0.001", lambda: Adam(0.001)),
    ]
    print(f"\nMNIST {TRAIN_SIZE} train / {TEST_SIZE} test, "
          f"CNN 1-8-16, {EPOCHS} epochs")
    header = " ".join(f"ep{e:<5}" for e in range(1, EPOCHS + 1))
    print(f"{'optimizer':<18} {header} {'test':>6} {'sec':>5}")
    for name, make in runs:
        started = time.perf_counter()
        model, history = train_deep_cnn(
            x_train, y_train, [1, 8, 16], classes=10, optimizer=make(),
            epochs=EPOCHS, batch_size=100, seed=0,
        )
        elapsed = time.perf_counter() - started
        losses = " ".join(f"{loss:<7.4f}" for loss in history)
        accuracy = deep_accuracy(x_test, y_test, model)
        print(f"{name:<18} {losses} {accuracy:>6.4f} {elapsed:>5.0f}",
              flush=True)


def main() -> None:
    compare_valley()
    compare_mnist()


if __name__ == "__main__":
    main()
