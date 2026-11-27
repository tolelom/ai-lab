import time

from numpy_nets.deep_cnn import deep_accuracy, train_deep_cnn
from numpy_nets.train_deep_cnn import load

RUNS = [
    ("A: 1 layer 8 kernels", [1, 8], [0, 1, 2]),
    ("B: 1 layer 32 kernels", [1, 32], [0, 1, 2]),
    ("C: 2 layers 32+64 kernels", [1, 32, 64], [1, 2]),
]
EPOCHS = 5


def main() -> None:
    x_train, y_train = load("train")
    x_test, y_test = load("t10k")
    print("name,seed,test_accuracy,seconds", flush=True)
    for name, channels, seeds in RUNS:
        for seed in seeds:
            started = time.perf_counter()
            model, _ = train_deep_cnn(
                x_train, y_train, channels, classes=10, learning_rate=0.1,
                epochs=EPOCHS, batch_size=100, seed=seed,
            )
            elapsed = time.perf_counter() - started
            accuracy = deep_accuracy(x_test, y_test, model)
            print(f"{name},{seed},{accuracy:.4f},{elapsed:.0f}", flush=True)


if __name__ == "__main__":
    main()
