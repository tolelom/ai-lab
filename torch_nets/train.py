import argparse
import time
from pathlib import Path

import torch

from mnist.loader import load_image_batch
from torch_nets.cnn import torch_accuracy, train_torch_cnn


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

    x_train, y_train = load_image_batch("train")
    x_test, y_test = load_image_batch("test")

    started = time.perf_counter()
    model, history = train_torch_cnn(
        x_train, y_train, channels, classes=10,
        learning_rate=args.lr, epochs=args.epochs,
        batch_size=args.batch, seed=args.seed,
    )
    elapsed = time.perf_counter() - started

    for epoch, loss in enumerate(history, start=1):
        print(f"epoch {epoch}: train loss {loss:.4f}")
    print(f"params         {sum(p.numel() for p in model.parameters()):,}")
    print(f"test accuracy  {torch_accuracy(x_test, y_test, model):.4f}")
    threads = torch.get_num_threads()
    print(f"training time  {elapsed:.1f}s  (threads {threads})")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.save)


if __name__ == "__main__":
    main()
