import math
import unittest
from collections.abc import Callable

from autograd.value import Value
from basics.gradient import numerical_derivative, numerical_gradient


class ForwardTest(unittest.TestCase):
    def test_computes_value_like_plain_numbers(self) -> None:
        a, b = Value(2.0), Value(-3.0)
        self.assertEqual((a * b + a).data, -4.0)

    def test_mixes_with_plain_numbers_on_either_side(self) -> None:
        a = Value(2.0)
        self.assertEqual((3 * a + 1).data, 7.0)
        self.assertEqual((a * 3 + 1).data, 7.0)


class BackwardTest(unittest.TestCase):
    def test_product_rule(self) -> None:
        a, b = Value(2.0), Value(-3.0)
        (a * b).backward()
        self.assertEqual(a.grad, -3.0)
        self.assertEqual(b.grad, 2.0)

    def test_node_used_twice_accumulates_gradient(self) -> None:
        a, b = Value(2.0), Value(-3.0)
        (a * b + a).backward()
        self.assertEqual(a.grad, -3.0 + 1.0)
        self.assertEqual(b.grad, 2.0)

    def test_diamond_waits_for_all_paths_before_passing_back(self) -> None:
        a = Value(3.0)
        b = a * 2
        c = a * 5
        d = b * c
        d.backward()
        self.assertEqual(a.grad, 2 * c.data + 5 * b.data)

    def test_matches_numerical_gradient(self) -> None:
        def expression(x: float, y: float, z: float) -> float:
            return x * y * z + x * x + 3 * y + 1

        x, y, z = Value(1.5), Value(-0.5), Value(2.0)
        expression(x, y, z).backward()

        numeric = numerical_gradient(
            lambda p: expression(*p), [1.5, -0.5, 2.0]
        )
        for value, approx in zip((x, y, z), numeric):
            self.assertAlmostEqual(value.grad, approx, places=6)


class MoreOperationsTest(unittest.TestCase):
    def check_against_numerical(
        self,
        build: Callable[[Value], Value],
        plain: Callable[[float], float],
        x: float,
    ) -> None:
        value = Value(x)
        out = build(value)
        out.backward()
        self.assertAlmostEqual(out.data, plain(x))
        self.assertAlmostEqual(value.grad, numerical_derivative(plain, x))

    def test_subtraction_and_negation(self) -> None:
        self.check_against_numerical(
            lambda v: 1 - v - (-v) * 3, lambda x: 1 - x + x * 3, 0.7
        )

    def test_power(self) -> None:
        self.check_against_numerical(lambda v: v**3, lambda x: x**3, 1.5)

    def test_exp(self) -> None:
        self.check_against_numerical(
            lambda v: v.exp(), lambda x: math.exp(x), 0.3
        )

    def test_sigmoid(self) -> None:
        self.check_against_numerical(
            lambda v: v.sigmoid(), lambda x: 1 / (1 + math.exp(-x)), -0.4
        )


if __name__ == "__main__":
    unittest.main()
