from typing import Protocol

import numpy as np


class Optimizer(Protocol):
    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        ...


class SGD:
    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = learning_rate

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        for param, grad in zip(params, grads, strict=True):
            param -= self.learning_rate * grad


class Momentum:
    def __init__(self, learning_rate: float, beta: float = 0.9) -> None:
        self.learning_rate = learning_rate
        self.beta = beta
        self.velocities: list[np.ndarray] = []

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        if not self.velocities:
            self.velocities = [np.zeros_like(param) for param in params]
        for param, grad, velocity in zip(
            params, grads, self.velocities, strict=True
        ):
            velocity *= self.beta
            velocity += grad
            param -= self.learning_rate * velocity


class Adam:
    def __init__(
        self,
        learning_rate: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.steps = 0
        self.means: list[np.ndarray] = []
        self.squares: list[np.ndarray] = []

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        if not self.means:
            self.means = [np.zeros_like(param) for param in params]
            self.squares = [np.zeros_like(param) for param in params]
        self.steps += 1
        mean_correction = 1 - self.beta1**self.steps
        square_correction = 1 - self.beta2**self.steps
        for param, grad, mean, square in zip(
            params, grads, self.means, self.squares, strict=True
        ):
            mean *= self.beta1
            mean += (1 - self.beta1) * grad
            square *= self.beta2
            square += (1 - self.beta2) * grad**2
            mean_hat = mean / mean_correction
            square_hat = square / square_correction
            param -= (
                self.learning_rate * mean_hat
                / (np.sqrt(square_hat) + self.epsilon)
            )
