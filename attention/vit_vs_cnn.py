import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from attention.vit import ViT
from mnist.loader import load_image_batch
from torch_nets.cnn import TorchCNN

EPOCHS = 5
BATCH = 100


def train_model(
    model: nn.Module, x: np.ndarray, y: np.ndarray, seed: int
) -> float:
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    inputs = torch.from_numpy(x).float()
    targets = torch.from_numpy(y)
    started = time.perf_counter()
    for epoch in range(EPOCHS):
        model.train()
        order = torch.from_numpy(rng.permutation(len(x)))
        losses = []
        for start in range(0, len(x), BATCH):
            batch = order[start:start + BATCH]
            optimizer.zero_grad()
            loss = F.cross_entropy(model(inputs[batch]), targets[batch])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"  epoch {epoch + 1}: loss {np.mean(losses):.4f}", flush=True)
    return time.perf_counter() - started


@torch.no_grad()
def accuracy(model: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    predictions = np.concatenate([
        model(torch.from_numpy(x[i:i + 1000]).float()).argmax(1).numpy()
        for i in range(0, len(x), 1000)
    ])
    return float((predictions == y).mean())


def main() -> None:
    x_train, y_train = load_image_batch("train")
    x_test, y_test = load_image_batch("test")
    torch.manual_seed(0)
    models = {
        "CNN (32, 64)": TorchCNN([1, 32, 64], image_size=28, classes=10),
        "ViT (7x7 patches)": ViT(image_size=28, patch=7, d_model=64,
                                 heads=4, layers=4, classes=10),
    }
    for name, model in models.items():
        params = sum(p.numel() for p in model.parameters())
        print(f"== {name}: {params:,} params", flush=True)
        seconds = train_model(model, x_train, y_train, seed=0)
        print(f"  training time {seconds:.0f}s")
        shifts = []
        for pixels in (0, 1, 2, 3, 4):
            shifted = np.roll(x_test, pixels, axis=3)
            shifts.append(f"{pixels}px {accuracy(model, shifted, y_test):.4f}")
        print("  test by shift: " + "  ".join(shifts), flush=True)


if __name__ == "__main__":
    main()
