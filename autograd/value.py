import math
from collections.abc import Callable


class Value:
    def __init__(self, data: float, parents: tuple["Value", ...] = ()) -> None:
        self.data = data
        self.grad = 0.0
        self.parents = parents
        self.pass_back: Callable[[], None] = lambda: None

    def __repr__(self) -> str:
        return f"Value(data={self.data}, grad={self.grad})"

    def __add__(self, other: "Value | float") -> "Value":
        other = as_value(other)
        out = Value(self.data + other.data, (self, other))

        def pass_back() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out.pass_back = pass_back
        return out

    def __mul__(self, other: "Value | float") -> "Value":
        other = as_value(other)
        out = Value(self.data * other.data, (self, other))

        def pass_back() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out.pass_back = pass_back
        return out

    def __pow__(self, exponent: float) -> "Value":
        out = Value(self.data**exponent, (self,))

        def pass_back() -> None:
            self.grad += exponent * self.data ** (exponent - 1) * out.grad

        out.pass_back = pass_back
        return out

    def exp(self) -> "Value":
        out = Value(math.exp(self.data), (self,))

        def pass_back() -> None:
            self.grad += out.data * out.grad

        out.pass_back = pass_back
        return out

    def sigmoid(self) -> "Value":
        out = Value(1 / (1 + math.exp(-self.data)), (self,))

        def pass_back() -> None:
            self.grad += out.data * (1 - out.data) * out.grad

        out.pass_back = pass_back
        return out

    def __neg__(self) -> "Value":
        return self * -1

    def __sub__(self, other: "Value | float") -> "Value":
        return self + (-as_value(other))

    def __radd__(self, other: float) -> "Value":
        return self + other

    def __rmul__(self, other: float) -> "Value":
        return self * other

    def __rsub__(self, other: float) -> "Value":
        return as_value(other) - self

    def backward(self) -> None:
        order: list[Value] = []
        visited: set[int] = set()

        def visit(node: Value) -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for parent in node.parents:
                visit(parent)
            order.append(node)

        visit(self)
        self.grad = 1.0
        for node in reversed(order):
            node.pass_back()


def as_value(x: "Value | float") -> Value:
    return x if isinstance(x, Value) else Value(x)
