import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from numpy_nets.deep_cnn import DeepCNN, require_folded

KERNEL = 3


class TorchCNN(nn.Module):
    def __init__(self, channels: list[int], image_size: int, classes: int):
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv2d(c_in, c_out, KERNEL)
            for c_in, c_out in zip(channels, channels[1:])
        )
        size = image_size
        for _ in self.convs:
            size = (size - KERNEL + 1) // 2
        self.dense = nn.Linear(channels[-1] * size * size, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = F.max_pool2d(F.relu(conv(x)), 2)
        return self.dense(x.flatten(start_dim=1))

    def load_numpy(self, model: DeepCNN) -> None:
        require_folded(model)
        with torch.no_grad():
            for conv, (kernels, biases) in zip(self.convs, model.convs):
                conv.weight.copy_(torch.from_numpy(kernels))
                conv.bias.copy_(torch.from_numpy(biases))
            self.dense.weight.copy_(torch.from_numpy(model.dense_weights.T))
            self.dense.bias.copy_(torch.from_numpy(model.dense_biases))


def torch_accuracy(
    x: np.ndarray, labels: np.ndarray, model: TorchCNN
) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(x), 1000):
            batch = torch.from_numpy(x[start:start + 1000]).float()
            predictions = model(batch).argmax(dim=1).numpy()
            correct += int((predictions == labels[start:start + 1000]).sum())
    return correct / len(x)


def train_torch_cnn(
    x: np.ndarray,
    labels: np.ndarray,
    channels: list[int],
    classes: int,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    seed: int,
) -> tuple[TorchCNN, list[float]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TorchCNN(channels, x.shape[-1], classes)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    inputs = torch.from_numpy(x).float()
    targets = torch.from_numpy(labels)
    history = []
    for _ in range(epochs):
        model.train()
        order = torch.from_numpy(rng.permutation(len(x)))
        batch_losses = []
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = F.cross_entropy(model(inputs[batch]), targets[batch])
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        history.append(float(np.mean(batch_losses)))
    return model, history
