from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import Iterable

from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


CLASS_ALIASES = {
    "oily": "oily",
    "oil": "oily",
    "dry": "dry",
    "normal": "normal",
    "combination": "combination",
    "combined": "combination",
    "sensitive": "sensitive",
}


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def normalize_class_name(name: str) -> str | None:
    clean = name.lower().strip().replace("-", "_").replace(" ", "_")

    for key, value in CLASS_ALIASES.items():
        if key in clean:
            return value

    return None


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def collect_images(source_dirs: list[Path]) -> list[tuple[Path, str]]:
    samples: list[tuple[Path, str]] = []

    for source_dir in source_dirs:
        if not source_dir.exists():
            print(f"[WARN] Missing source: {source_dir}")
            continue

        for image_path in source_dir.rglob("*"):
            if not image_path.is_file() or not is_image(image_path):
                continue

            # Try to infer class from parent folders
            class_name = None
            for parent in image_path.parents:
                if parent == source_dir.parent:
                    break
                maybe_class = normalize_class_name(parent.name)
                if maybe_class:
                    class_name = maybe_class
                    break

            if class_name is None:
                continue

            samples.append((image_path, class_name))

    return samples


def split_samples(
    samples: list[tuple[Path, str]],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, list[tuple[Path, str]]]:
    random.seed(seed)

    by_class: dict[str, list[tuple[Path, str]]] = {}
    for sample in samples:
        by_class.setdefault(sample[1], []).append(sample)

    splits = {"train": [], "val": [], "test": []}

    for class_name, class_samples in by_class.items():
        random.shuffle(class_samples)

        n = len(class_samples)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        splits["train"].extend(class_samples[:train_end])
        splits["val"].extend(class_samples[train_end:val_end])
        splits["test"].extend(class_samples[val_end:])

        print(
            f"{class_name}: total={n}, "
            f"train={len(class_samples[:train_end])}, "
            f"val={len(class_samples[train_end:val_end])}, "
            f"test={len(class_samples[val_end:])}"
        )

    return splits


def copy_split(
    splits: dict[str, list[tuple[Path, str]]],
    output_dir: Path,
    validate_images: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, samples in splits.items():
        for idx, (src, class_name) in enumerate(samples):
            if validate_images and not is_valid_image(src):
                print(f"[SKIP] Invalid image: {src}")
                continue

            dst_dir = output_dir / split_name / class_name
            dst_dir.mkdir(parents=True, exist_ok=True)

            dst_name = f"{src.stem}_{abs(hash(str(src))) % 100000000}{src.suffix.lower()}"
            dst = dst_dir / dst_name

            if not dst.exists():
                shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--validate-images", action="store_true")
    parser.add_argument("sources", nargs="+")
    args = parser.parse_args()

    source_dirs = [Path(p) for p in args.sources]
    output_dir = Path(args.output)

    samples = collect_images(source_dirs)

    print(f"Collected samples: {len(samples)}")

    if not samples:
        raise RuntimeError("No skin type images found. Check folder names/classes.")

    splits = split_samples(
        samples=samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    copy_split(
        splits=splits,
        output_dir=output_dir,
        validate_images=args.validate_images,
    )

    print(f"Processed dataset saved to: {output_dir}")


if __name__ == "__main__":
    main()
