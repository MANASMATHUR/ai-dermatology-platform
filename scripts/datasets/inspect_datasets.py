from __future__ import annotations

import os
from pathlib import Path
from collections import Counter
import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
LABEL_EXTS = {".json", ".xml", ".txt", ".csv", ".mat", ".npy", ".npz", ".pkl"}


def count_files(path: Path) -> dict:
    exts = Counter()
    total_files = 0
    image_files = 0
    label_files = 0

    if not path.exists():
        return {
            "exists": False,
            "total_files": 0,
            "image_files": 0,
            "label_files": 0,
            "extensions": {},
        }

    for file in path.rglob("*"):
        if file.is_file():
            total_files += 1
            ext = file.suffix.lower()
            exts[ext] += 1
            if ext in IMAGE_EXTS:
                image_files += 1
            if ext in LABEL_EXTS:
                label_files += 1

    return {
        "exists": True,
        "total_files": total_files,
        "image_files": image_files,
        "label_files": label_files,
        "extensions": dict(exts.most_common(20)),
    }


def flatten_datasets(data: dict) -> list[dict]:
    items = []
    for group_name, group in data.get("datasets", {}).items():
        for dataset_name, cfg in group.items():
            items.append(
                {
                    "group": group_name,
                    "name": dataset_name,
                    "path": cfg["path"],
                    "task": cfg.get("task"),
                    "type": cfg.get("type"),
                    "status": cfg.get("status"),
                }
            )
    return items


def main() -> None:
    registry_path = Path("configs/datasets/dataset_registry.yaml")
    if not registry_path.exists():
        raise FileNotFoundError(f"Registry not found: {registry_path}")

    registry = yaml.safe_load(registry_path.read_text())
    datasets = flatten_datasets(registry)

    print("\n=== DATASET INSPECTION REPORT ===\n")

    for ds in datasets:
        path = Path(ds["path"])
        stats = count_files(path)

        print(f"GROUP: {ds['group']}")
        print(f"NAME : {ds['name']}")
        print(f"TASK : {ds['task']}")
        print(f"TYPE : {ds['type']}")
        print(f"PATH : {path}")
        print(f"EXISTS: {stats['exists']}")
        print(f"TOTAL FILES: {stats['total_files']}")
        print(f"IMAGE FILES: {stats['image_files']}")
        print(f"LABEL FILES: {stats['label_files']}")
        print(f"EXTENSIONS: {stats['extensions']}")
        print("-" * 80)


if __name__ == "__main__":
    main()
