import argparse
import time
from pathlib import Path

import numpy as np
import torch

from detection.augment import SceneAugment
from detection.boxes import iou_matrix
from detection.grid import (
    BOX_WEIGHT,
    BoxLoss,
    Detection,
    GridDetector,
    Target,
    decode,
    detection_loss,
    encode_targets,
)
from detection.scenes import Scene, make_scene
from mnist.loader import Split, load_image_batch

def make_scenes(split: Split, count: int, seed: int) -> list[Scene]:
    images, labels = load_image_batch(split)
    digits = images[:, 0]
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
    with torch.no_grad():
        logits = model(scene_images(scenes).to(model_device(model))).cpu()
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


def model_device(model: GridDetector) -> torch.device:
    return next(model.parameters()).device


def scene_images(scenes: list[Scene]) -> torch.Tensor:
    images = np.stack([s[0] for s in scenes])
    if images.ndim == 3:
        images = images[:, None]
    return torch.from_numpy(images).float()


def scene_tensors(scenes: list[Scene]) -> tuple[torch.Tensor, list[Target]]:
    targets = [encode_targets(boxes, classes) for _, boxes, classes in scenes]
    return scene_images(scenes), targets


def train(
    scenes: list[Scene],
    epochs: int,
    batch_size: int,
    seed: int,
    box_loss: BoxLoss = "mse",
    box_weight: float = BOX_WEIGHT,
    batchnorm: bool = False,
    augment: SceneAugment | None = None,
    device: str = "cpu",
    width: int = 1,
    depth: int = 1,
) -> GridDetector:
    torch.manual_seed(seed)
    first = scenes[0][0]
    model = GridDetector(
        batchnorm, first.shape[0] if first.ndim == 3 else 1, width, depth
    )
    model.to(device)
    fit(
        model, scenes, epochs, batch_size, seed, 1e-3,
        box_loss, box_weight, augment,
    )
    return model


def fit(
    model: GridDetector,
    scenes: list[Scene],
    epochs: int,
    batch_size: int,
    seed: int,
    learning_rate: float,
    box_loss: BoxLoss,
    box_weight: float,
    augment: SceneAugment | None,
) -> None:
    rng = np.random.default_rng(seed)
    device = model_device(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    images, targets = scene_tensors(scenes)
    images = images.to(device)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(scenes))
        losses = []
        for start in range(0, len(scenes), batch_size):
            batch = order[start:start + batch_size]
            if augment is None:
                inputs = images[torch.from_numpy(batch).to(device)]
                batch_targets = [targets[i] for i in batch]
            else:
                inputs, batch_targets = scene_tensors(
                    [augment(scenes[i], rng) for i in batch]
                )
                inputs = inputs.to(device)
            optimizer.zero_grad()
            loss = detection_loss(
                model(inputs), batch_targets, box_loss, box_weight
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"epoch {epoch + 1}: loss {np.mean(losses):.3f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-scenes", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--box-loss", choices=["mse", "giou"], default="mse")
    parser.add_argument("--box-weight", type=float, default=BOX_WEIGHT)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()

    train_scenes = make_scenes("train", args.train_scenes, seed=args.seed)
    test_scenes = make_scenes("test", 2000, seed=args.seed + 1)

    started = time.perf_counter()
    model = train(
        train_scenes, args.epochs, args.batch, args.seed,
        args.box_loss, args.box_weight,
    )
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
