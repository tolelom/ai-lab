import unittest

from basics.gradient import (
    gradient_descent,
    numerical_derivative,
    numerical_gradient,
)
from basics.network import sigmoid, step


def bowl(params: list[float]) -> float:
    x, y = params
    return x**2 + y**2


class NumericalDerivativeTest(unittest.TestCase):
    def test_slope_of_square_at_three_is_six(self) -> None:
        slope = numerical_derivative(lambda x: x**2, 3.0)
        self.assertAlmostEqual(slope, 6.0, places=6)

    def test_slope_is_negative_where_function_goes_down(self) -> None:
        slope = numerical_derivative(lambda x: x**2, -2.0)
        self.assertAlmostEqual(slope, -4.0, places=6)

    def test_sigmoid_slope_at_zero_is_quarter(self) -> None:
        self.assertAlmostEqual(numerical_derivative(sigmoid, 0.0), 0.25)

    def test_step_slope_is_zero_away_from_threshold(self) -> None:
        self.assertEqual(numerical_derivative(step, -1.0), 0)
        self.assertEqual(numerical_derivative(step, 1.0), 0)


class NumericalGradientTest(unittest.TestCase):
    def test_returns_slope_for_each_parameter(self) -> None:
        grad = numerical_gradient(bowl, [3.0, -4.0])
        self.assertAlmostEqual(grad[0], 6.0, places=6)
        self.assertAlmostEqual(grad[1], -8.0, places=6)

    def test_does_not_modify_input(self) -> None:
        params = [3.0, -4.0]
        numerical_gradient(bowl, params)
        self.assertEqual(params, [3.0, -4.0])


class GradientDescentTest(unittest.TestCase):
    def test_reaches_bottom_of_bowl(self) -> None:
        result = gradient_descent(
            bowl, [3.0, -4.0], learning_rate=0.1, steps=100
        )
        self.assertLess(bowl(result), 1e-6)

    def test_too_large_learning_rate_diverges(self) -> None:
        result = gradient_descent(
            bowl, [3.0, -4.0], learning_rate=1.1, steps=20
        )
        self.assertGreater(bowl(result), bowl([3.0, -4.0]))


if __name__ == "__main__":
    unittest.main()
