import argparse
import time
from pathlib import Path

from data_paths import DATA_DIR
from detection.compare_box_loss import detect
from detection.compare_regularization import strict_map
from detection.evaluation import average_precision
from detection.scenes import Scene
from detection.train import train
from synth3d.dataset import load_scenes

SYNTH_DIR = DATA_DIR / "synth3d"
SHAPES = ["cube", "cylinder", "sphere", "cone"]
HOLD_OUT = 300


def load_style(directory: Path, style: str) -> list[Scene]:
    scenes: list[Scene] = []
    for path in sorted(directory.glob(f"train_{style}*.npz")):
        scenes += load_scenes(path)
    return scenes


def option_value(options: list[str], prefix: str) -> int:
    for option in options:
        if option.startswith(prefix) and option[len(prefix):].isdigit():
            return int(option[len(prefix):])
    return 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=SYNTH_DIR / "v1")
    parser.add_argument("--test", type=Path,
                        default=SYNTH_DIR / "v1" / "test_random.npz")
    parser.add_argument("--runs", nargs="+",
                        default=["plain", "flat", "random"],
                        help="style plus options, e.g. random+bn+w2+d2")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    test = load_scenes(args.test)
    truth = [(boxes, classes) for _, boxes, classes in test]
    print(f"test: {len(test)} scenes from {args.test.name}")
    print(f"\n{'run':<16} {'train':>6} {'own val .5':>10} {'test .5':>8} "
          f"{'test .5:.95':>11} " + " ".join(f"{s:>8}" for s in SHAPES)
          + f" {'params':>8} {'sec':>5}")
    for run in args.runs:
        style, *options = run.split("+")
        scenes = load_style(args.data, style)
        started = time.perf_counter()
        model = train(
            scenes[:-HOLD_OUT], args.epochs, 64, 0, "giou", 5.0,
            batchnorm="bn" in options, device=args.device,
            width=option_value(options, "w"),
            depth=option_value(options, "d"),
        )
        elapsed = time.perf_counter() - started
        params = sum(p.numel() for p in model.parameters())
        own, _ = strict_map(model, scenes[-HOLD_OUT:])
        loose, strict = strict_map(model, test)
        detections = detect(model, test)
        per_shape = [
            average_precision(detections, truth, c, 0.5)
            for c in range(len(SHAPES))
        ]
        print(f"{run:<16} {len(scenes) - HOLD_OUT:>6} {own:>10.3f} "
              f"{loose:>8.3f} {strict:>11.3f} "
              + " ".join(f"{ap:>8.3f}" for ap in per_shape)
              + f" {params:>8,} {elapsed:>5.0f}", flush=True)


if __name__ == "__main__":
    main()
