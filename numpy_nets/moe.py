from typing import NamedTuple

import numpy as np

from numpy_nets.dense import cross_entropy, one_hot, softmax


class Expert(NamedTuple):
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray


class MoE(NamedTuple):
    router_w: np.ndarray
    router_b: np.ndarray
    experts: list[Expert]


class MoECache(NamedTuple):
    x: np.ndarray
    router_probs: np.ndarray
    chosen: np.ndarray
    gates: np.ndarray
    hidden: list[np.ndarray]
    expert_logits: np.ndarray
    logits: np.ndarray


def init_moe(
    inputs: int, experts: int, hidden: int, classes: int, seed: int
) -> MoE:
    rng = np.random.default_rng(seed)
    expert_list = [
        Expert(
            rng.normal(size=(inputs, hidden)) * np.sqrt(2 / inputs),
            np.zeros(hidden),
            rng.normal(size=(hidden, classes)) * np.sqrt(1 / hidden),
            np.zeros(classes),
        )
        for _ in range(experts)
    ]
    router_w = rng.normal(size=(inputs, experts)) * 0.01
    return MoE(router_w, np.zeros(experts), expert_list)


def moe_forward(x: np.ndarray, model: MoE) -> tuple[np.ndarray, MoECache]:
    router_probs = softmax(x @ model.router_w + model.router_b)
    chosen = router_probs.argmax(axis=1)
    gates = router_probs[np.arange(len(x)), chosen]

    classes = len(model.experts[0].b2)
    expert_logits = np.zeros((len(x), classes))
    hidden = []
    for e, expert in enumerate(model.experts):
        rows = chosen == e
        h = np.maximum(x[rows] @ expert.w1 + expert.b1, 0)
        hidden.append(h)
        expert_logits[rows] = h @ expert.w2 + expert.b2

    logits = gates[:, None] * expert_logits
    cache = MoECache(
        x, router_probs, chosen, gates, hidden, expert_logits, logits
    )
    return softmax(logits), cache


def balance_loss(
    router_probs: np.ndarray, chosen: np.ndarray, experts: int
) -> float:
    fraction = np.bincount(chosen, minlength=experts) / len(chosen)
    mean_prob = router_probs.mean(axis=0)
    return float(experts * np.sum(fraction * mean_prob))


def moe_loss(
    x: np.ndarray, targets: np.ndarray, model: MoE, balance_weight: float
) -> float:
    probs, cache = moe_forward(x, model)
    experts = len(model.experts)
    balance = balance_loss(cache.router_probs, cache.chosen, experts)
    return cross_entropy(probs, targets) + balance_weight * balance


def moe_backward(
    probs: np.ndarray,
    targets: np.ndarray,
    cache: MoECache,
    model: MoE,
    balance_weight: float,
) -> MoE:
    batch = len(probs)
    experts = len(model.experts)
    dlogits = (probs - targets) / batch

    dgates = np.sum(dlogits * cache.expert_logits, axis=1)
    chosen_one_hot = one_hot(cache.chosen, experts)
    drouter_probs = dgates[:, None] * chosen_one_hot

    fraction = np.bincount(cache.chosen, minlength=experts) / batch
    drouter_probs = drouter_probs + balance_weight * experts * fraction / batch

    p = cache.router_probs
    dz = p * (drouter_probs - np.sum(drouter_probs * p, axis=1, keepdims=True))
    router_w = cache.x.T @ dz
    router_b = dz.sum(axis=0)

    dexpert_logits = cache.gates[:, None] * dlogits
    expert_grads = []
    for e, expert in enumerate(model.experts):
        rows = cache.chosen == e
        x_rows, h = cache.x[rows], cache.hidden[e]
        dout = dexpert_logits[rows]
        dh = (dout @ expert.w2.T) * (h > 0)
        expert_grads.append(
            Expert(x_rows.T @ dh, dh.sum(axis=0), h.T @ dout, dout.sum(axis=0))
        )
    return MoE(router_w, router_b, expert_grads)


def moe_accuracy(x: np.ndarray, labels: np.ndarray, model: MoE) -> float:
    probs, _ = moe_forward(x, model)
    return float((probs.argmax(axis=1) == labels).mean())


def update(model: MoE, grads: MoE, learning_rate: float) -> MoE:
    experts = [
        Expert(*(p - learning_rate * g for p, g in zip(expert, gexpert)))
        for expert, gexpert in zip(model.experts, grads.experts)
    ]
    return MoE(
        model.router_w - learning_rate * grads.router_w,
        model.router_b - learning_rate * grads.router_b,
        experts,
    )


def train_moe(
    x: np.ndarray,
    labels: np.ndarray,
    experts: int,
    hidden: int,
    classes: int,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    balance_weight: float,
    seed: int,
) -> tuple[MoE, list[float]]:
    rng = np.random.default_rng(seed)
    model = init_moe(x.shape[1], experts, hidden, classes, seed)
    targets = one_hot(labels, classes)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        batch_losses = []
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            probs, cache = moe_forward(x[batch], model)
            batch_losses.append(cross_entropy(probs, targets[batch]))
            grads = moe_backward(
                probs, targets[batch], cache, model, balance_weight
            )
            model = update(model, grads, learning_rate)
        history.append(float(np.mean(batch_losses)))
    return model, history
