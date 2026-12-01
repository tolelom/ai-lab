import time

import numpy as np

from mnist.loader import load_image_batch
from numpy_nets.deep_cnn import deep_accuracy, train_deep_cnn
from numpy_nets.optimizers import SGD

LEARNING_RATES = [0.05, 0.2, 0.5, 1.0, 2.0]
TRAIN_SIZE = 6000
TEST_SIZE = 2000
EPOCHS = 5


def main() -> None:
    x_train, y_train = load_image_batch("train")
    x_test, y_test = load_image_batch("test")
    x_train, y_train = x_train[:TRAIN_SIZE], y_train[:TRAIN_SIZE]
    x_test, y_test = x_test[:TEST_SIZE], y_test[:TEST_SIZE]
    print(f"MNIST {TRAIN_SIZE} train / {TEST_SIZE} test, CNN 1-8-16, "
          f"SGD, {EPOCHS} epochs")
    header = " ".join(f"ep{e:<5}" for e in range(1, EPOCHS + 1))
    print(f"{'lr':>5} {'BN':>3} {header} {'test':>6} {'sec':>4}")
    for learning_rate in LEARNING_RATES:
        for batchnorm in (False, True):
            started = time.perf_counter()
            with np.errstate(all="ignore"):
                model, history = train_deep_cnn(
                    x_train, y_train, [1, 8, 16], classes=10,
                    optimizer=SGD(learning_rate), epochs=EPOCHS,
                    batch_size=100, seed=0, batchnorm=batchnorm,
                )
                accuracy = deep_accuracy(x_test, y_test, model)
            elapsed = time.perf_counter() - started
            losses = " ".join(f"{loss:<7.4f}" for loss in history)
            mark = "on" if batchnorm else "-"
            print(f"{learning_rate:>5} {mark:>3} {losses} {accuracy:>6.4f} "
                  f"{elapsed:>4.0f}", flush=True)


if __name__ == "__main__":
    main()
