from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn

from attention.transformer import TinyGPT


def matching_opens(text: str) -> dict[int, int]:
    stack: list[int] = []
    pairs = {}
    for position, char in enumerate(text):
        if char == "(":
            stack.append(position)
        elif char == ")" and stack:
            pairs[position] = stack.pop()
    return pairs


@contextmanager
def capture_attention(model: TinyGPT) -> Iterator[list[torch.Tensor]]:
    weights: list[torch.Tensor] = []

    def keep(
        module: nn.Module, inputs: tuple, output: tuple[torch.Tensor, ...]
    ) -> None:
        weights.append(output[1].detach())

    handles = [
        block.attention.register_forward_hook(keep) for block in model.blocks
    ]
    try:
        yield weights
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def ablate_heads(
    model: TinyGPT, heads: set[tuple[int, int]]
) -> Iterator[None]:
    handles = []
    for layer, block in enumerate(model.blocks):
        chosen = [head for where, head in heads if where == layer]
        if not chosen:
            continue
        head_size = block.attention.out.in_features // block.attention.heads

        def silence(
            module: nn.Module, inputs: tuple[torch.Tensor, ...],
            chosen: list[int] = chosen, head_size: int = head_size,
        ) -> tuple[torch.Tensor]:
            mixed = inputs[0].clone()
            for head in chosen:
                mixed[..., head * head_size:(head + 1) * head_size] = 0
            return (mixed,)

        handles.append(block.attention.out.register_forward_pre_hook(silence))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
