from basics.network import Layer, layer_forward, sigmoid


def neuron_gradient(
    inputs: list[float], weights: list[float], bias: float, target: float
) -> tuple[list[float], float]:
    z = sum(w * x for w, x in zip(weights, inputs, strict=True)) + bias
    y = sigmoid(z)

    dloss_dy = 2 * (y - target)
    dy_dz = y * (1 - y)
    dloss_dz = dloss_dy * dy_dz

    dloss_dweights = [dloss_dz * x for x in inputs]
    dloss_dbias = dloss_dz * 1
    return dloss_dweights, dloss_dbias


def network_gradient(
    inputs: list[float], targets: list[float], layers: list[Layer]
) -> list[Layer]:
    activations = [inputs]
    for layer in layers:
        activations.append(layer_forward(activations[-1], layer, sigmoid))

    outputs = activations[-1]
    dloss_doutputs = [
        2 * (y - t) / len(outputs)
        for y, t in zip(outputs, targets, strict=True)
    ]
    dloss_dz = [d * y * (1 - y) for d, y in zip(dloss_doutputs, outputs)]

    grads = []
    layer_inputs_list = activations[:-1]
    for layer, layer_inputs in zip(
        reversed(layers), reversed(layer_inputs_list)
    ):
        grads.append(
            Layer(
                weights=[[d * x for x in layer_inputs] for d in dloss_dz],
                biases=dloss_dz,
            )
        )
        dloss_dinputs = [
            sum(d * row[i] for d, row in zip(dloss_dz, layer.weights))
            for i in range(len(layer_inputs))
        ]
        dloss_dz = [
            d * a * (1 - a) for d, a in zip(dloss_dinputs, layer_inputs)
        ]
    grads.reverse()
    return grads
