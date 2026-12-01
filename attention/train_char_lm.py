import argparse
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from attention.char_data import CharCodec, random_batch, stdlib_corpus
from attention.transformer import TinyGPT


@torch.no_grad()
def estimate_loss(
    model: TinyGPT, data: torch.Tensor, context: int, batches: int
) -> float:
    model.eval()
    rng = np.random.default_rng(123)
    losses = []
    for _ in range(batches):
        inputs, targets = random_batch(data, 32, context, rng)
        logits = model(inputs)
        losses.append(F.cross_entropy(logits.transpose(1, 2), targets).item())
    model.train()
    return float(np.mean(losses))


def train_model(
    model: TinyGPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    steps: int,
    learning_rate: float,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    started = time.perf_counter()
    for step in range(1, steps + 1):
        inputs, targets = random_batch(train_data, 32, model.context, rng)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(inputs).transpose(1, 2), targets)
        loss.backward()
        optimizer.step()
        if step % 500 == 0 or step == 1:
            val = estimate_loss(model, val_data, model.context, 20)
            elapsed = time.perf_counter() - started
            print(f"step {step:>5}: train {loss.item():.3f}  val {val:.3f}"
                  f"  ({elapsed:.0f}s)", flush=True)


def unigram_loss(train: list[int], val: list[int]) -> float:
    counts = Counter(train)
    total = len(train)
    return float(-np.mean([math.log(counts[t] / total) for t in val]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bytes", type=int, default=1_000_000)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()

    text = stdlib_corpus(args.bytes)
    codec = CharCodec(text)
    ids = codec.encode(text)
    split = int(len(ids) * 0.9)
    train_data = torch.tensor(ids[:split])
    val_data = torch.tensor(ids[split:])
    vocab = len(codec.chars)
    print(f"corpus {len(text):,} chars, vocab {vocab}")
    print(f"baseline: uniform {math.log(vocab):.3f}"
          f"  unigram {unigram_loss(ids[:split], ids[split:]):.3f}")

    torch.manual_seed(args.seed)
    model = TinyGPT(vocab, args.context, args.d_model, args.heads,
                    args.layers)
    params = sum(p.numel() for p in model.parameters())
    print(f"model params {params:,}")
    train_model(model, train_data, val_data, args.steps, args.lr, args.seed)

    prompt = torch.tensor([codec.encode("def ")])
    sample = model.generate(prompt, steps=400, temperature=0.8)
    print("---- sample ----")
    print(codec.decode(sample[0].tolist()))
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        config = {k: v for k, v in vars(args).items() if k != "save"}
        torch.save({"model": model.state_dict(), "chars": codec.chars,
                    "config": config}, args.save)


if __name__ == "__main__":
    main()
