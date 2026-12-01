import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from game_vision.world import ART_A, ART_B, BINS, CLASSES, dataset

TRAIN_SIZES = [500, 5000]
EPOCHS = 15
BATCH = 50


def tiny_cnn(channels: int) -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 8 * 8, BINS + 1),
    )


def fit(model: nn.Module, x: np.ndarray, y: np.ndarray) -> None:
    rng = np.random.default_rng(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    inputs = torch.from_numpy(x).float()
    targets = torch.from_numpy(y).long()
    model.train()
    for _ in range(EPOCHS):
        order = torch.from_numpy(rng.permutation(len(x)))
        for start in range(0, len(x), BATCH):
            batch = order[start:start + BATCH]
            optimizer.zero_grad()
            F.cross_entropy(model(inputs[batch]), targets[batch]).backward()
            optimizer.step()


@torch.no_grad()
def accuracy(model: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    predictions = model(torch.from_numpy(x).float()).argmax(1).numpy()
    return float((predictions == y).mean())


@torch.no_grad()
def microseconds_per_frame(model: nn.Module, frame: np.ndarray) -> float:
    model.eval()
    single = torch.from_numpy(frame[None]).float()
    for _ in range(20):
        model(single)
    started = time.perf_counter()
    for _ in range(500):
        model(single)
    return (time.perf_counter() - started) / 500 * 1e6


def main() -> None:
    torch.set_num_threads(1)
    rgb_a, seg_a, y_a = dataset(2000, ART_A, seed=100)
    rgb_b, seg_b, y_b = dataset(2000, ART_B, seed=100)
    print("task: is the player visible, and in which of 8 columns (9 classes)")
    print("game state: exact by construction, a lookup per frame")
    print(f"\n{'input':<14} {'train':>5} {'art A test':>10} "
          f"{'art B test':>10} {'us/frame':>9}")
    for count in TRAIN_SIZES:
        rgb, seg, y = dataset(count, ART_A, seed=1)
        for name, train_x, test_a, test_b, channels in [
            ("segmentation", seg, seg_a, seg_b, CLASSES),
            ("colour pixels", rgb, rgb_a, rgb_b, 3),
        ]:
            model = tiny_cnn(channels)
            fit(model, train_x, y)
            print(f"{name:<14} {count:>5} "
                  f"{accuracy(model, test_a, y_a):>10.3f} "
                  f"{accuracy(model, test_b, y_b):>10.3f} "
                  f"{microseconds_per_frame(model, test_a[0]):>9.0f}",
                  flush=True)


if __name__ == "__main__":
    main()
