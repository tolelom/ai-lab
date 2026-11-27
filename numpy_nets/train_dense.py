import argparse
import time
from pathlib import Path

from mnist.loader import load_images, load_labels
from numpy_nets.dense import accuracy, train

DATA = Path(__file__).resolve().parents[1] / "data" / "mnist"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--init", choices=["xavier", "uniform"],
                        default="xavier")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    x_train = load_images(DATA / "train-images-idx3-ubyte.gz")
    y_train = load_labels(DATA / "train-labels-idx1-ubyte.gz")
    x_test = load_images(DATA / "t10k-images-idx3-ubyte.gz")
    y_test = load_labels(DATA / "t10k-labels-idx1-ubyte.gz")

    started = time.perf_counter()
    params, history = train(
        x_train, y_train, [784, args.hidden, 10],
        learning_rate=args.lr, epochs=args.epochs,
        batch_size=args.batch, seed=args.seed, init=args.init,
    )
    elapsed = time.perf_counter() - started

    for epoch, loss in enumerate(history, start=1):
        print(f"epoch {epoch}: train loss {loss:.4f}")
    print(f"train accuracy {accuracy(x_train, y_train, params):.4f}")
    print(f"test accuracy  {accuracy(x_test, y_test, params):.4f}")
    print(f"training time  {elapsed:.1f}s")


if __name__ == "__main__":
    main()
