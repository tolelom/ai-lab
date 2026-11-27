def neuron(x1: float, x2: float, w1: float, w2: float, b: float) -> int:
    ret = x1 * w1 + x2 * w2 + b
    return int(0 < ret)


def and_gate(x1: int, x2: int) -> int:
    return neuron(x1, x2, 1, 1, -1.5)


def or_gate(x1: int, x2: int) -> int:
    return neuron(x1, x2, 1, 1, -0.5)


def nand_gate(x1: int, x2: int) -> int:
    return neuron(x1, x2, -1, -1, 1.5)


def xor_gate(x1: int, x2: int) -> int:
    s1 = nand_gate(x1, x2)
    s2 = or_gate(x1, x2)
    return and_gate(s1, s2)
