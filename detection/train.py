import argparse
import time
from pathlib import Path

import numpy as np
import torch

from detection.boxes import iou_matrix
from detection.scenes import make_scene
from detection.grid import (
    Detection,
    GridDetector,
    Target,
    decode,
    detection_loss,
    encode_targets,
)
from mnist.loader import load_images, load_labels

DATA = Path(__file__).resolve().parents[1] / "data"
Scene = tuple[np.ndarray, np.ndarray, np.ndarray]


def make_scenes(prefix: str, count: int, seed: int) -> list[Scene]:
    images = load_images(DATA / "mnist" / f"{prefix}-images-idx3-ubyte.gz")
    labels = load_labels(DATA / "mnist" / f"{prefix}-labels-idx1-ubyte.gz")
    digits = images.reshape(-1, 28, 28)
    rng = np.random.default_rng(seed)
    return [make_scene(digits, labels, rng) for _ in range(count)]


def match(
    detections: list[Detection], boxes: np.ndarray, classes: np.ndarray
) -> tuple[int, int]:
    taken = np.zeros(len(boxes), dtype=bool)
    true_positive = duplicate = 0
    for detection in sorted(detections, key=lambda d: -d.score):
        overlaps = iou_matrix(detection.box[None], boxes)[0]
        hits = (overlaps >= 0.5) & (classes == detection.cls)
        if hits.any():
            best = int(np.argmax(np.where(hits, overlaps, -1)))
            if taken[best]:
                duplicate += 1
            else:
                taken[best] = True
                true_positive += 1
    return true_positive, duplicate


def evaluate(
    model: GridDetector, scenes: list[Scene], threshold: float
) -> dict[str, float]:
    model.eval()
    images = torch.from_numpy(np.stack([s[0] for s in scenes])[:, None])
    with torch.no_grad():
        logits = model(images.float())
    found = hits = duplicates = objects = 0
    for scene_logits, (_, boxes, classes) in zip(logits, scenes):
        detections = decode(scene_logits, threshold)
        true_positive, duplicate = match(detections, boxes, classes)
        found += len(detections)
        hits += true_positive
        duplicates += duplicate
        objects += len(boxes)
    return {
        "precision": hits / max(found, 1),
        "recall": hits / objects,
        "duplicates": duplicates,
        "detections": found,
        "objects": objects,
    }


def train(
    scenes: list[Scene], epochs: int, batch_size: int, seed: int
) -> GridDetector:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GridDetector()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    images = torch.from_numpy(np.stack([s[0] for s in scenes])[:, None])
    images = images.float()
    targets: list[Target] = [encode_targets(b, c) for _, b, c in scenes]
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(scenes))
        losses = []
        for start in range(0, len(scenes), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = detection_loss(
                model(images[batch]), [targets[i] for i in batch]
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"epoch {epoch + 1}: loss {np.mean(losses):.3f}", flush=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-scenes", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()

    train_scenes = make_scenes("train", args.train_scenes, seed=args.seed)
    test_scenes = make_scenes("t10k", 2000, seed=args.seed + 1)

    started = time.perf_counter()
    model = train(train_scenes, args.epochs, args.batch, args.seed)
    print(f"training time {time.perf_counter() - started:.0f}s")
    for threshold in (0.3, 0.5, 0.7):
        result = evaluate(model, test_scenes, threshold)
        print(f"threshold {threshold}: " + "  ".join(
            f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
            for k, v in result.items()
        ))
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.save)


if __name__ == "__main__":
    main()
