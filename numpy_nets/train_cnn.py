import argparse
import time
from pathlib import Path

import numpy as np

from mnist.loader import load_image_batch
from numpy_nets.cnn import cnn_accuracy, train_cnn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()

    x_train, y_train = load_image_batch("train")
    x_test, y_test = load_image_batch("test")

    started = time.perf_counter()
    params, history = train_cnn(
        x_train, y_train, channels=args.channels, classes=10,
        learning_rate=args.lr, epochs=args.epochs,
        batch_size=args.batch, seed=args.seed,
    )
    elapsed = time.perf_counter() - started

    for epoch, loss in enumerate(history, start=1):
        print(f"epoch {epoch}: train loss {loss:.4f}")
    weights = sum(p.size for p in params)
    print(f"params         {weights:,}")
    print(f"train accuracy {cnn_accuracy(x_train, y_train, params):.4f}")
    print(f"test accuracy  {cnn_accuracy(x_test, y_test, params):.4f}")
    print(f"training time  {elapsed:.1f}s")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save, **params._asdict())


if __name__ == "__main__":
    main()
