import torch
from torch.nn import functional as F

from attention.char_data import CharCodec, stdlib_corpus
from attention.interpret import ablate_heads, capture_attention, matching_opens
from attention.transformer import TinyGPT
from data_paths import MODELS_DIR

CHECKPOINT = MODELS_DIR / "char_lm.pt"


def load() -> tuple[TinyGPT, CharCodec, str]:
    saved = torch.load(CHECKPOINT)
    config = saved["config"]
    text = stdlib_corpus(config["bytes"])
    codec = CharCodec(text)
    if codec.chars != saved["chars"]:
        raise RuntimeError("corpus differs from the one the model saw")
    model = TinyGPT(
        len(codec.chars), config["context"], config["d_model"],
        config["heads"], config["layers"],
    )
    model.load_state_dict(saved["model"])
    model.eval()
    validation = text[int(len(text) * 0.9):]
    return model, codec, validation


def windows(
    codec: CharCodec, text: str, context: int
) -> tuple[torch.Tensor, list[list[tuple[int, int]]]]:
    rows, closes = [], []
    for start in range(0, len(text) - context - 1, context + 1):
        chunk = text[start:start + context + 1]
        rows.append(codec.encode(chunk))
        closes.append([
            (close - 1, open_)
            for close, open_ in matching_opens(chunk).items()
        ])
    return torch.tensor(rows), closes


def scores(
    model: TinyGPT, tokens: torch.Tensor, close_mask: torch.Tensor,
    close_id: int,
) -> tuple[float, float, float]:
    with torch.no_grad():
        logits = model(tokens[:, :-1])
    targets = tokens[:, 1:]
    losses = F.cross_entropy(
        logits.transpose(1, 2), targets, reduction="none"
    )
    hits = logits.argmax(-1)[close_mask] == close_id
    return (
        float(losses.mean()),
        float(losses[close_mask].mean()),
        float(hits.float().mean()),
    )


def main() -> None:
    model, codec, validation = load()
    context = model.context
    tokens, closes = windows(codec, validation, context)
    close_mask = torch.zeros(tokens.shape[0], context, dtype=torch.bool)
    for row, pairs in enumerate(closes):
        for query, _ in pairs:
            close_mask[row, query] = True
    close_id = codec.index[")"]
    layers, heads = len(model.blocks), model.blocks[0].attention.heads
    print(f"{tokens.shape[0]} windows, {int(close_mask.sum())} positions "
          f"whose next char is a matched ')'")

    with torch.no_grad(), capture_attention(model) as weights:
        model(tokens[:, :-1])
    print("\nprobe: share of ')' predictions whose strongest attention "
          "lands on the matching '('")
    probe = {}
    for layer in range(layers):
        for head in range(heads):
            found = [
                int(weights[layer][row, head, query].argmax()) == open_
                for row, pairs in enumerate(closes)
                for query, open_ in pairs
            ]
            probe[layer, head] = sum(found) / len(found)
        print(f"  layer {layer}: " + "  ".join(
            f"h{head} {probe[layer, head]:.2f}" for head in range(heads)
        ))

    base = scores(model, tokens, close_mask, close_id)
    print(f"\n{'ablated':<12} {'loss all':>9} {'loss before )':>14} "
          f"{'predicts )':>11}")
    print(f"{'none':<12} {base[0]:>9.3f} {base[1]:>14.3f} {base[2]:>11.3f}")
    for layer in range(layers):
        for head in range(heads):
            with ablate_heads(model, {(layer, head)}):
                result = scores(model, tokens, close_mask, close_id)
            mark = " <- probe best" if probe[layer, head] == max(
                probe.values()) else ""
            print(f"{f'L{layer} h{head}':<12} {result[0]:>9.3f} "
                  f"{result[1]:>14.3f} {result[2]:>11.3f}{mark}", flush=True)


if __name__ == "__main__":
    main()
