import unittest

import numpy as np
import torch

from numpy_nets.deep_cnn import (
    deep_backward,
    deep_forward,
    init_deep_cnn,
    step,
)
from numpy_nets.dense import one_hot
from numpy_nets.test_deep_cnn import line_images
from torch_nets.cnn import TorchCNN, torch_accuracy, train_torch_cnn


def build_pair(seed: int) -> tuple:
    ours = init_deep_cnn([1, 3, 4], image_size=16, classes=3, seed=seed)
    theirs = TorchCNN([1, 3, 4], image_size=16, classes=3).double()
    theirs.load_numpy(ours)
    return ours, theirs


class SameWeightsTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.x = rng.normal(size=(5, 1, 16, 16))
        self.labels = np.array([0, 2, 1, 1, 0])
        self.ours, self.theirs = build_pair(seed=0)

    def test_forward_gives_same_probabilities(self) -> None:
        expected, _ = deep_forward(self.x, self.ours)
        logits = self.theirs(torch.from_numpy(self.x))
        probs = torch.softmax(logits, dim=1).detach().numpy()
        np.testing.assert_allclose(probs, expected, atol=1e-12)

    def test_backward_gives_same_gradients(self) -> None:
        probs, cache = deep_forward(self.x, self.ours)
        targets = one_hot(self.labels, 3)
        grads = deep_backward(probs, targets, cache, self.ours)

        logits = self.theirs(torch.from_numpy(self.x))
        loss = torch.nn.functional.cross_entropy(
            logits, torch.from_numpy(self.labels)
        )
        loss.backward()

        for conv, (gk, gb) in zip(self.theirs.convs, grads.convs):
            np.testing.assert_allclose(conv.weight.grad.numpy(), gk)
            np.testing.assert_allclose(conv.bias.grad.numpy(), gb)
        np.testing.assert_allclose(
            self.theirs.dense.weight.grad.numpy().T, grads.dense_weights
        )
        np.testing.assert_allclose(
            self.theirs.dense.bias.grad.numpy(), grads.dense_biases
        )

    def test_one_sgd_step_lands_on_same_weights(self) -> None:
        probs, cache = deep_forward(self.x, self.ours)
        grads = deep_backward(probs, one_hot(self.labels, 3), cache, self.ours)
        stepped = step(self.ours, grads, learning_rate=0.1)

        optimizer = torch.optim.SGD(self.theirs.parameters(), lr=0.1)
        optimizer.zero_grad()
        logits = self.theirs(torch.from_numpy(self.x))
        torch.nn.functional.cross_entropy(
            logits, torch.from_numpy(self.labels)
        ).backward()
        optimizer.step()

        np.testing.assert_allclose(
            self.theirs.convs[0].weight.detach().numpy(),
            stepped.convs[0].kernels,
        )


class TrainTorchCNNTest(unittest.TestCase):
    def test_learns_vertical_versus_horizontal_lines(self) -> None:
        x, labels = line_images(size=16, seed=0)
        model, _ = train_torch_cnn(
            x, labels, [1, 4, 4], classes=2, learning_rate=0.5,
            epochs=5, batch_size=20, seed=0,
        )
        self.assertGreater(torch_accuracy(x, labels, model), 0.95)


if __name__ == "__main__":
    unittest.main()
