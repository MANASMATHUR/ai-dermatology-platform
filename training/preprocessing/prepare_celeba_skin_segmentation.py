"""Prepare binary skin masks from CelebAMask-HQ face parsing masks."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


INCLUDED_PARTS = ("skin", "nose", "l_ear", "r_ear", "neck", "neck_l")
EXCLUDED_PARTS = (
    "hair",
    "l_brow",
    "r_brow",
    "l_eye",
    "r_eye",
    "eye_g",
    "u_lip",
    "l_lip",
    "mouth",
    "ear_r",
    "hat",
    "cloth",
)


@dataclass(frozen=True)
class PreparedPair:
    image: str
    mask: str


def _mask_group(image_id: int) -> str:
    return str(image_id // 2000)


def _image_id(path: Path) -> int | None:
    try:
        return int(path.stem)
    except ValueError:
        return None


def _parse_mask_name(mask_path: Path) -> tuple[int, str] | None:
    stem = mask_path.stem
    if "_" not in stem:
        return None
    image_id_text, part = stem.split("_", 1)
    try:
        return int(image_id_text), part
    except ValueError:
        return None


def _discover_parts(mask_root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for root, _, files in os.walk(mask_root):
        for filename in files:
            if not filename.endswith(".png"):
                continue
            parsed = _parse_mask_name(Path(root) / filename)
            if parsed is None:
                continue
            _, part = parsed
            counts[part] = counts.get(part, 0) + 1
    return dict(sorted(counts.items()))


def _load_binary_mask(mask_path: Path) -> np.ndarray:
    with Image.open(mask_path) as img:
        return np.asarray(img.convert("L")) > 0


def _resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    mask_image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    resized = mask_image.resize(size, resample=Image.Resampling.NEAREST)
    return np.asarray(resized) > 0


def _save_mask(mask: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(output_path)


def _write_manifest(path: Path, pairs: list[PreparedPair]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{pair.image} {pair.mask}\n" for pair in pairs),
        encoding="utf-8",
    )


def _write_dataset_format(
    output_root: Path,
    source_root: Path,
    source_parts: dict[str, int],
    total_pairs: int,
    split_counts: dict[str, int],
    skipped_count: int,
) -> None:
    included = ", ".join(INCLUDED_PARTS)
    excluded = ", ".join(EXCLUDED_PARTS)
    source_classes = "\n".join(f"- `{name}`: {count}" for name, count in source_parts.items())
    split_lines = "\n".join(f"- `{name}`: {count}" for name, count in split_counts.items())
    output_root.joinpath("DATASET_FORMAT.md").write_text(
        f"""# Skin Segmentation From CelebAMask-HQ

This dataset contains binary skin masks derived from CelebAMask-HQ-style face parsing masks.

## Source

- Source root: `{source_root.as_posix()}`
- Source images: `CelebA-HQ-img/*.jpg`
- Source masks: `CelebAMask-HQ-mask-anno/<group>/<image_id>_<part>.png`

## Source Mask Classes Found

{source_classes}

## Binary Mask Rule

- Included as skin: {included}
- Excluded from skin: {excluded}
- Output mask values: `0` for background or excluded parts, `255` for skin-like parts.
- Original source images and masks are not overwritten.

## Output Layout

- `masks/<image_id>.png`: generated binary mask.
- `splits/train.txt`, `splits/val.txt`, `splits/test.txt`: each line is `<source_image> <processed_mask>`.
- `summary.json`: machine-readable generation summary.
- `skipped_files.txt`: files skipped during pair validation.

## Split Counts

{split_lines}

## Validation

- Image-mask pairs created: {total_pairs}
- Skipped files: {skipped_count}
- Validation checks: source image exists, at least one included source part exists, generated mask is non-empty, and final generated mask size matches source image size.
- CelebAMask-HQ source part masks are resized with nearest-neighbor interpolation when their native resolution differs from the source image.

## Language Safety

These masks support AI-estimated visual indicators for skin segmentation. They are not a medical diagnosis and users should consult a dermatologist for medical concerns.
""",
        encoding="utf-8",
    )


def prepare_dataset(source_root: Path, output_root: Path, seed: int) -> dict[str, object]:
    image_root = source_root / "CelebA-HQ-img"
    mask_root = source_root / "CelebAMask-HQ-mask-anno"
    output_mask_root = output_root / "masks"
    split_root = output_root / "splits"

    if not image_root.is_dir():
        raise FileNotFoundError(f"Missing source image directory: {image_root}")
    if not mask_root.is_dir():
        raise FileNotFoundError(f"Missing source mask directory: {mask_root}")
    if output_root.resolve() == source_root.resolve():
        raise ValueError("Output root must not be the source root")

    output_root.mkdir(parents=True, exist_ok=True)
    source_parts = _discover_parts(mask_root)
    print(f"discovered {len(source_parts)} source mask classes", file=sys.stderr)
    pairs: list[PreparedPair] = []
    skipped: list[str] = []
    resized_pairs = 0

    image_paths = sorted(image_root.glob("*.jpg"), key=lambda path: int(path.stem))
    for idx, image_path in enumerate(image_paths, start=1):
        image_id = _image_id(image_path)
        if image_id is None:
            skipped.append(f"{image_path.as_posix()}\tinvalid_image_id")
            continue

        group = str(image_id // 2000)
        combined: np.ndarray | None = None
        found_parts: list[str] = []
        for part in INCLUDED_PARTS:
            part_path = mask_root / group / f"{image_id:05d}_{part}.png"
            if not part_path.is_file():
                continue
            part_mask = _load_binary_mask(part_path)
            combined = part_mask if combined is None else np.logical_or(combined, part_mask)
            found_parts.append(part)

        if combined is None:
            skipped.append(f"{image_path.as_posix()}\tmissing_included_parts")
            continue
        if not bool(combined.any()):
            skipped.append(f"{image_path.as_posix()}\tempty_generated_mask")
            continue

        with Image.open(image_path) as source_image:
            image_size = source_image.size
        mask_size = (combined.shape[1], combined.shape[0])
        if image_size != mask_size:
            combined = _resize_mask(combined, image_size)
            resized_pairs += 1
            mask_size = (combined.shape[1], combined.shape[0])
            if image_size != mask_size:
                skipped.append(
                    f"{image_path.as_posix()}\tsize_mismatch_image_{image_size[0]}x{image_size[1]}_mask_{mask_size[0]}x{mask_size[1]}"
                )
                continue

        output_mask_path = output_mask_root / f"{image_id:05d}.png"
        _save_mask(combined, output_mask_path)
        pairs.append(
            PreparedPair(
                image=image_path.as_posix(),
                mask=output_mask_path.as_posix(),
            )
        )
        if idx % 5000 == 0:
            print(f"processed {idx} source images", file=sys.stderr)

    rng = random.Random(seed)
    rng.shuffle(pairs)
    total = len(pairs)
    train_count = int(total * 0.8)
    val_count = int(total * 0.1)
    train_pairs = pairs[:train_count]
    val_pairs = pairs[train_count : train_count + val_count]
    test_pairs = pairs[train_count + val_count :]
    splits = {"train": train_pairs, "val": val_pairs, "test": test_pairs}

    for split_name, split_pairs in splits.items():
        _write_manifest(split_root / f"{split_name}.txt", split_pairs)

    output_root.joinpath("skipped_files.txt").write_text(
        "".join(f"{item}\n" for item in skipped),
        encoding="utf-8",
    )
    split_counts = {name: len(split_pairs) for name, split_pairs in splits.items()}
    summary: dict[str, object] = {
        "source_root": source_root.as_posix(),
        "output_root": output_root.as_posix(),
        "source_mask_classes_found": source_parts,
        "included_parts": list(INCLUDED_PARTS),
        "excluded_parts": list(EXCLUDED_PARTS),
        "image_mask_pairs_created": total,
        "split_counts": split_counts,
        "skipped_files": len(skipped),
        "resized_masks": resized_pairs,
        "mask_value_background": 0,
        "mask_value_skin": 255,
    }
    output_root.joinpath("summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_dataset_format(
        output_root=output_root,
        source_root=source_root,
        source_parts=source_parts,
        total_pairs=total,
        split_counts=split_counts,
        skipped_count=len(skipped),
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("datasets/extracted/segmentation/CelebAMask-HQ"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("datasets/processed/skin_segmentation_from_celeba"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = prepare_dataset(
        source_root=args.source_root,
        output_root=args.output_root,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
