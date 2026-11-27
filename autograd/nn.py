from autograd.value import Value
from basics.xor import XOR_INPUTS, XOR_TARGETS


class Neuron:
    def __init__(self, weights: list[Value], bias: Value) -> None:
        self.weights = weights
        self.bias = bias

    def __call__(self, inputs: list[Value | float]) -> Value:
        z = sum((w * x for w, x in zip(self.weights, inputs)), self.bias)
        return z.sigmoid()


class MLP:
    def __init__(self, sizes: list[int], params: list[float]) -> None:
        values = [Value(p) for p in params]
        self.layers: list[list[Neuron]] = []
        start = 0
        for n_in, n_out in zip(sizes, sizes[1:]):
            rows = []
            for _ in range(n_out):
                rows.append(values[start:start + n_in])
                start += n_in
            biases = values[start:start + n_out]
            start += n_out
            self.layers.append(
                [Neuron(row, bias) for row, bias in zip(rows, biases)]
            )
        self.values = values

    def __call__(self, inputs: list[Value | float]) -> list[Value]:
        outputs: list[Value | float] = inputs
        for layer in self.layers:
            outputs = [neuron(outputs) for neuron in layer]
        return outputs

    def parameters(self) -> list[Value]:
        return self.values

    def zero_grad(self) -> None:
        for p in self.values:
            p.grad = 0.0


def xor_loss_value(mlp: MLP) -> Value:
    squared = [
        (mlp(list(x))[0] - t) ** 2 for x, t in zip(XOR_INPUTS, XOR_TARGETS)
    ]
    return sum(squared, Value(0.0)) * (1 / len(squared))


def train_xor_autograd(
    init: list[float], learning_rate: float, steps: int
) -> list[float]:
    mlp = MLP([2, 2, 1], init)
    for _ in range(steps):
        mlp.zero_grad()
        xor_loss_value(mlp).backward()
        for p in mlp.parameters():
            p.data -= learning_rate * p.grad
    return [p.data for p in mlp.parameters()]
