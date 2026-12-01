import argparse
import time
from pathlib import Path

from mnist.loader import load_image_batch
from numpy_nets.deep_cnn import deep_accuracy, save_model, train_deep_cnn
from numpy_nets.optimizers import SGD, Adam, Momentum

OPTIMIZERS = {"sgd": SGD, "momentum": Momentum, "adam": Adam}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--channels", default="1,32,64")
    parser.add_argument("--optimizer", choices=OPTIMIZERS, default="sgd")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batchnorm", action="store_true")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    channels = [int(c) for c in args.channels.split(",")]

    x_train, y_train = load_image_batch("train")
    x_test, y_test = load_image_batch("test")

    started = time.perf_counter()
    model, history = train_deep_cnn(
        x_train, y_train, channels, classes=10,
        optimizer=OPTIMIZERS[args.optimizer](args.lr),
        epochs=args.epochs,
        batch_size=args.batch, seed=args.seed, batchnorm=args.batchnorm,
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
