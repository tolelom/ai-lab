import unittest

import numpy as np
import torch

from numpy_nets.deep_cnn import (
    deep_backward,
    deep_forward,
    init_deep_cnn,
    parameters,
)
from numpy_nets.dense import one_hot
from numpy_nets.optimizers import SGD, Adam, Momentum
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

    def test_optimizer_steps_land_on_same_weights(self) -> None:
        pairs = [
            (SGD(0.1), lambda p: torch.optim.SGD(p, lr=0.1)),
            (
                Momentum(0.1),
                lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9),
            ),
            (Adam(0.01), lambda p: torch.optim.Adam(p, lr=0.01)),
        ]
        targets = one_hot(self.labels, 3)
        for ours_optimizer, make_theirs in pairs:
            with self.subTest(optimizer=type(ours_optimizer).__name__):
                ours, theirs = build_pair(seed=0)
                theirs_optimizer = make_theirs(theirs.parameters())
                for _ in range(3):
                    probs, cache = deep_forward(self.x, ours)
                    grads = deep_backward(probs, targets, cache, ours)
                    ours_optimizer.step(parameters(ours), parameters(grads))

                    theirs_optimizer.zero_grad()
                    logits = theirs(torch.from_numpy(self.x))
                    torch.nn.functional.cross_entropy(
                        logits, torch.from_numpy(self.labels)
                    ).backward()
                    theirs_optimizer.step()

                np.testing.assert_allclose(
                    theirs.convs[0].weight.detach().numpy(),
                    ours.convs[0].kernels,
                )
                np.testing.assert_allclose(
                    theirs.dense.weight.detach().numpy().T,
                    ours.dense_weights,
                )


class LoadNumpyTest(unittest.TestCase):
    def test_rejects_unfolded_batchnorm(self) -> None:
        ours = init_deep_cnn([1, 3], 16, 3, seed=0, batchnorm=True)
        theirs = TorchCNN([1, 3], image_size=16, classes=3).double()
        with self.assertRaisesRegex(ValueError, "fold_batchnorm"):
            theirs.load_numpy(ours)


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
