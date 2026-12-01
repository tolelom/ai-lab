import time

import torch

from attention.bpe import BpeCodec
from attention.char_data import CharCodec, stdlib_corpus
from attention.train_char_lm import estimate_loss, train_model
from attention.transformer import TinyGPT

MERGES = [0, 256, 1024]
CONTEXT = 128
STEPS = 3000


def main() -> None:
    text = stdlib_corpus(1_000_000)
    split = int(len(text) * 0.9)
    train_text, val_text = text[:split], text[split:]
    unseen = set(val_text) - set(train_text)
    if unseen:
        raise RuntimeError(f"validation has unseen characters: {unseen}")

    results = []
    for merges in MERGES:
        codec = CharCodec(train_text) if merges == 0 else BpeCodec(
            train_text, merges
        )
        vocab = len(codec.chars) if merges == 0 else codec.vocab_size
        train_ids = torch.tensor(codec.encode(train_text))
        val_ids = torch.tensor(codec.encode(val_text))
        chars_per_token = len(val_text) / len(val_ids)
        print(f"== merges {merges}: vocab {vocab}, "
              f"{chars_per_token:.2f} chars/token", flush=True)

        torch.manual_seed(0)
        model = TinyGPT(vocab, CONTEXT, 128, 4, 4)
        started = time.perf_counter()
        train_model(model, train_ids, val_ids, STEPS, 1e-3, 0)
        elapsed = time.perf_counter() - started
        per_token = estimate_loss(model, val_ids, CONTEXT, 100)
        prompt = torch.tensor([codec.encode("def ")])
        sample = codec.decode(
            model.generate(prompt, steps=120, temperature=0.8)[0].tolist()
        )
        results.append((
            merges, vocab, chars_per_token, per_token,
            per_token / chars_per_token, elapsed, sample,
        ))

    print(f"\n{'merges':>6} {'vocab':>6} {'chars/tok':>9} {'loss/tok':>9} "
          f"{'loss/char':>9} {'context chars':>13} {'sec':>5}")
    for merges, vocab, cpt, per_token, per_char, elapsed, _ in results:
        print(f"{merges:>6} {vocab:>6} {cpt:>9.2f} {per_token:>9.3f} "
              f"{per_char:>9.3f} {CONTEXT * cpt:>13.0f} {elapsed:>5.0f}")
    for merges, *_, sample in results:
        print(f"\n---- sample, merges {merges} ----\n{sample[:400]}")


if __name__ == "__main__":
    main()
