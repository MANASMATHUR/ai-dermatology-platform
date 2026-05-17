from __future__ import annotations

import shutil
from pathlib import Path
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_MAP = {
    "oily": "oily",
    "dry": "dry",
    "normal": "normal",
    "combination": "combination",
}


SPLIT_MAP = {
    "train": "train",
    "valid": "val",
    "val": "val",
    "test": "test",
}


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def normalize_class(name: str) -> str | None:
    key = name.lower().strip().replace(" ", "_").replace("-", "_")
    return CLASS_MAP.get(key)


def copy_dataset(source: Path, output: Path) -> None:
    if not source.exists():
        print(f"[WARN] Missing source: {source}")
        return

    print(f"\nProcessing source: {source}")

    copied = 0
    skipped = 0

    for split_dir in source.iterdir():
        if not split_dir.is_dir():
            continue

        split_name = SPLIT_MAP.get(split_dir.name.lower())
        if split_name is None:
            continue

        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue

            class_name = normalize_class(class_dir.name)
            if class_name is None:
                print(f"[SKIP CLASS] {class_dir}")
                continue

            dst_dir = output / split_name / class_name
            dst_dir.mkdir(parents=True, exist_ok=True)

            for img in class_dir.rglob("*"):
                if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
                    continue

                if not is_valid_image(img):
                    skipped += 1
                    print(f"[BAD IMAGE] {img}")
                    continue

                safe_source_name = source.name.replace(" ", "_")
                dst_name = f"{safe_source_name}_{img.stem}_{abs(hash(str(img))) % 100000000}{img.suffix.lower()}"
                dst = dst_dir / dst_name

                if not dst.exists():
                    shutil.copy2(img, dst)
                    copied += 1

    print(f"Copied: {copied}, skipped: {skipped}")


def count_output(output: Path) -> None:
    print("\nFinal counts:")
    for split in ["train", "val", "test"]:
        split_path = output / split
        if not split_path.exists():
            continue

        print(f"\n{split}:")
        for class_dir in sorted(split_path.iterdir()):
            if class_dir.is_dir():
                count = len([p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS])
                print(f"  {class_dir.name}: {count}")


def main() -> None:
    output = Path("datasets/processed/skin_type")

    # Clean old processed skin type data before rebuilding
    if output.exists():
        shutil.rmtree(output)

    sources = [
        Path("datasets/extracted/skin_type/skin_type_classification_dataset"),
        Path("datasets/extracted/skin_type/Oily-Dry-Skin-Dataset"),
    ]

    for source in sources:
        copy_dataset(source, output)

    count_output(output)
    print(f"\nSaved processed dataset to: {output}")


if __name__ == "__main__":
    main()
