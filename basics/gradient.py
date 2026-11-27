from collections.abc import Callable


def numerical_derivative(
    f: Callable[[float], float], x: float, h: float = 1e-4
) -> float:
    return (f(x + h) - f(x - h)) / (2 * h)


def numerical_gradient(
    f: Callable[[list[float]], float], params: list[float]
) -> list[float]:
    grad = []
    for i in range(len(params)):
        def f_along_i(value: float) -> float:
            moved = params.copy()
            moved[i] = value
            return f(moved)

        grad.append(numerical_derivative(f_along_i, params[i]))
    return grad


def descend(
    gradient: Callable[[list[float]], list[float]],
    init: list[float],
    learning_rate: float,
    steps: int,
) -> list[float]:
    params = init.copy()
    for _ in range(steps):
        grad = gradient(params)
        params = [p - learning_rate * g for p, g in zip(params, grad)]
    return params


def gradient_descent(
    f: Callable[[list[float]], float],
    init: list[float],
    learning_rate: float,
    steps: int,
) -> list[float]:
    def gradient(params: list[float]) -> list[float]:
        return numerical_gradient(f, params)

    return descend(gradient, init, learning_rate, steps)
