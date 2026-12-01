import unittest

import numpy as np

from numpy_nets.optimizers import SGD, Adam, Momentum


class SGDTest(unittest.TestCase):
    def test_moves_against_gradient_in_place(self) -> None:
        param = np.array([1.0, -2.0])
        SGD(learning_rate=0.1).step([param], [np.array([0.5, -1.0])])
        np.testing.assert_allclose(param, [0.95, -1.9])


class MomentumTest(unittest.TestCase):
    def test_steady_gradient_builds_up_speed(self) -> None:
        param = np.array([0.0])
        optimizer = Momentum(learning_rate=0.1, beta=0.9)
        moves = []
        for _ in range(3):
            before = param.copy()
            optimizer.step([param], [np.array([1.0])])
            moves.append(float((before - param)[0]))
        np.testing.assert_allclose(moves, [0.1, 0.19, 0.271])

    def test_keeps_separate_velocity_per_array(self) -> None:
        first, second = np.array([0.0]), np.array([0.0])
        optimizer = Momentum(learning_rate=1.0, beta=0.5)
        optimizer.step([first, second], [np.array([1.0]), np.array([-1.0])])
        optimizer.step([first, second], [np.array([1.0]), np.array([-1.0])])
        np.testing.assert_allclose(first, [-2.5])
        np.testing.assert_allclose(second, [2.5])


class AdamTest(unittest.TestCase):
    def test_first_step_size_ignores_gradient_scale(self) -> None:
        for scale in (1e-4, 1.0, 1e4):
            with self.subTest(scale=scale):
                param = np.array([0.0, 0.0])
                Adam(learning_rate=0.01).step(
                    [param], [np.array([scale, -scale])]
                )
                np.testing.assert_allclose(param, [-0.01, 0.01], rtol=1e-3)

    def test_noisy_coordinate_moves_less_than_steady_one(self) -> None:
        param = np.array([0.0, 0.0])
        optimizer = Adam(learning_rate=0.01)
        for t in range(100):
            sign = 1.0 if t % 2 == 0 else -1.0
            optimizer.step([param], [np.array([1.0, 0.1 + sign])])
        steady, noisy = np.abs(param)
        self.assertGreater(steady, 5 * noisy)


if __name__ == "__main__":
    unittest.main()
