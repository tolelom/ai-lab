import unittest

import numpy as np
import torch

from numpy_nets.batchnorm import (
    batchnorm_backward,
    batchnorm_forward,
    batchnorm_inference,
    init_batchnorm,
)
from numpy_nets.test_cnn import numeric_grad


def channel_batch(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shift = np.array([5.0, -3.0, 0.0])[None, :, None, None]
    scale = np.array([4.0, 0.1, 1.0])[None, :, None, None]
    return rng.normal(size=(6, 3, 4, 4)) * scale + shift


class BatchNormForwardTest(unittest.TestCase):
    def test_each_channel_comes_out_zero_mean_unit_variance(self) -> None:
        out, _ = batchnorm_forward(channel_batch(0), init_batchnorm(3))
        np.testing.assert_allclose(out.mean(axis=(0, 2, 3)), 0, atol=1e-12)
        np.testing.assert_allclose(out.var(axis=(0, 2, 3)), 1, rtol=1e-3)

    def test_gamma_and_beta_set_scale_and_shift(self) -> None:
        bn = init_batchnorm(3)
        bn.gamma[:] = [2.0, 1.0, 0.5]
        bn.beta[:] = [1.0, 0.0, -1.0]
        out, _ = batchnorm_forward(channel_batch(0), bn)
        np.testing.assert_allclose(
            out.mean(axis=(0, 2, 3)), [1.0, 0.0, -1.0], atol=1e-12
        )
        np.testing.assert_allclose(
            out.std(axis=(0, 2, 3)), [2.0, 1.0, 0.5], rtol=1e-3
        )


class BatchNormBackwardTest(unittest.TestCase):
    def test_matches_numerical_gradient(self) -> None:
        x = channel_batch(1)
        bn = init_batchnorm(3)
        bn.gamma[:] = [1.5, 0.7, -0.4]
        bn.beta[:] = [0.2, -0.1, 0.3]
        weights = np.random.default_rng(2).normal(size=x.shape)

        def loss() -> float:
            out, _ = batchnorm_forward(x, bn)
            return float((out * weights).sum())

        _, cache = batchnorm_forward(x, bn)
        dx, dgamma, dbeta = batchnorm_backward(weights, cache)
        for name, grad, array in [
            ("x", dx, x), ("gamma", dgamma, bn.gamma), ("beta", dbeta, bn.beta)
        ]:
            with self.subTest(param=name):
                np.testing.assert_allclose(
                    grad, numeric_grad(loss, array), atol=1e-5
                )


class BatchNormTorchTest(unittest.TestCase):
    def test_training_step_matches_torch(self) -> None:
        x = channel_batch(3)
        weights = np.random.default_rng(4).normal(size=x.shape)
        bn = init_batchnorm(3)
        out, cache = batchnorm_forward(x, bn)
        dx, dgamma, dbeta = batchnorm_backward(weights, cache)

        layer = torch.nn.BatchNorm2d(3).double()
        x_torch = torch.from_numpy(x).requires_grad_()
        out_torch = layer(x_torch)
        (out_torch * torch.from_numpy(weights)).sum().backward()

        np.testing.assert_allclose(out, out_torch.detach().numpy())
        np.testing.assert_allclose(dx, x_torch.grad.numpy())
        np.testing.assert_allclose(dgamma, layer.weight.grad.numpy())
        np.testing.assert_allclose(dbeta, layer.bias.grad.numpy())
        np.testing.assert_allclose(bn.running_mean, layer.running_mean)
        np.testing.assert_allclose(bn.running_var, layer.running_var)


class BatchNormInferenceTest(unittest.TestCase):
    def test_image_result_does_not_depend_on_batch_mates(self) -> None:
        bn = init_batchnorm(3)
        for seed in range(20):
            batchnorm_forward(channel_batch(seed), bn)
        batch = channel_batch(99)
        together = batchnorm_inference(batch, bn)
        alone = batchnorm_inference(batch[:1], bn)
        np.testing.assert_allclose(alone, together[:1])

    def test_running_statistics_track_data(self) -> None:
        bn = init_batchnorm(3)
        for seed in range(100):
            batchnorm_forward(channel_batch(seed), bn)
        np.testing.assert_allclose(
            bn.running_mean, [5.0, -3.0, 0.0], atol=0.3
        )
        np.testing.assert_allclose(
            bn.running_var, [16.0, 0.01, 1.0], rtol=0.15
        )


if __name__ == "__main__":
    unittest.main()
