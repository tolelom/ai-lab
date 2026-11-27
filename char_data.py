import sysconfig
from pathlib import Path

import numpy as np
import torch


class CharCodec:
    def __init__(self, text: str) -> None:
        self.chars = sorted(set(text))
        self.index = {c: i for i, c in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        return [self.index[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)


def stdlib_corpus(max_bytes: int) -> str:
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    parts = []
    size = 0
    for path in sorted(stdlib.glob("*.py")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        text = "".join(c for c in text if c.isascii())
        parts.append(text)
        size += len(text)
        if size >= max_bytes:
            break
    return "".join(parts)


def random_batch(
    data: torch.Tensor,
    batch_size: int,
    context: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = rng.integers(0, len(data) - context - 1, size=batch_size)
    inputs = torch.stack([data[s:s + context] for s in starts])
    targets = torch.stack([data[s + 1:s + context + 1] for s in starts])
    return inputs, targets
