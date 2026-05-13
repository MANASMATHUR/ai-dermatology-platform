"""acne_dataset.py — YOLO-format acne detection dataset loader."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


def _require_torch():
    try:
        import torch
        from torch.utils.data import Dataset
        return torch, Dataset
    except ImportError as exc:
        raise ImportError("PyTorch is required for dataset loading. pip install torch") from exc


def validate_dataset_dir(images_dir: str, labels_dir: str) -> None:
    """Raise clear errors if dataset directories are missing or empty."""
    img_path = Path(images_dir)
    lbl_path = Path(labels_dir)

    if not img_path.exists():
        raise FileNotFoundError(
            f"Dataset images directory not found: {images_dir}\n"
            "Set 'dataset.train_dir' in your training config YAML."
        )
    if not lbl_path.exists():
        raise FileNotFoundError(
            f"Dataset labels directory not found: {labels_dir}\n"
            "Expected YOLO-format .txt label files alongside images."
        )

    images = list(img_path.glob("*.jpg")) + list(img_path.glob("*.png")) + list(img_path.glob("*.jpeg"))
    if not images:
        raise ValueError(f"No images found in {images_dir}. Expected .jpg/.png files.")

    logger.info("Dataset validated: %d images in %s", len(images), images_dir)


class AcneDetectionDataset:
    """
    YOLO-format acne detection dataset.

    Requires PyTorch and a populated dataset directory.
    Raises FileNotFoundError with actionable messages if data is missing.
    """

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        image_size: int = 640,
        transform: Callable | None = None,
        classes: list[str] | None = None,
    ):
        torch, Dataset = _require_torch()
        self._Dataset = Dataset

        validate_dataset_dir(images_dir, labels_dir)

        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.image_size = image_size
        self.transform = transform
        self.classes = classes or ["papule", "pustule", "nodule", "whitehead", "blackhead", "cystic_acne"]

        self.image_paths = sorted(
            list(self.images_dir.glob("*.jpg")) +
            list(self.images_dir.glob("*.png")) +
            list(self.images_dir.glob("*.jpeg"))
        )
        logger.info("AcneDetectionDataset: %d samples loaded", len(self.image_paths))

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import cv2
        import numpy as np

        img_path = self.image_paths[idx]
        label_path = self.labels_dir / (img_path.stem + ".txt")

        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes: list[list[float]] = []
        class_ids: list[int] = []

        if label_path.exists():
            for line in label_path.read_text().strip().splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id, cx, cy, bw, bh = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    boxes.append([cx, cy, bw, bh])
                    class_ids.append(cls_id)

        sample = {"image": image, "boxes": boxes, "class_ids": class_ids, "image_path": str(img_path)}

        if self.transform:
            sample = self.transform(sample)

        return sample


def build_acne_dataloaders(config: dict[str, Any]):
    """
    Build train/val DataLoaders from config dict.
    Raises FileNotFoundError if dataset paths are not configured.
    """
    torch, _ = _require_torch()
    from torch.utils.data import DataLoader, random_split

    ds_cfg = config["dataset"]
    train_dir = ds_cfg.get("train_dir", "")
    val_dir = ds_cfg.get("val_dir", "")

    if not train_dir:
        raise ValueError("dataset.train_dir must be set in the training config YAML.")

    # Derive labels dir (YOLO convention: images/ → labels/)
    train_labels = str(Path(train_dir).parent / "labels" / Path(train_dir).name)

    full_dataset = AcneDetectionDataset(
        images_dir=train_dir,
        labels_dir=train_labels,
        image_size=ds_cfg.get("image_size", 640),
        classes=ds_cfg.get("classes"),
    )

    if val_dir:
        val_labels = str(Path(val_dir).parent / "labels" / Path(val_dir).name)
        val_dataset = AcneDetectionDataset(images_dir=val_dir, labels_dir=val_labels, image_size=ds_cfg.get("image_size", 640))
        train_dataset = full_dataset
    else:
        val_split = ds_cfg.get("val_split", 0.2)
        val_size = max(1, int(len(full_dataset) * val_split))
        train_size = len(full_dataset) - val_size
        generator = torch.Generator().manual_seed(config.get("experiment", {}).get("seed", 42))
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

    batch_size = config.get("training", {}).get("batch_size", 16)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, collate_fn=_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=_collate_fn)

    return train_loader, val_loader


def _collate_fn(batch: list[dict]) -> dict[str, Any]:
    return {
        "images": [s["image"] for s in batch],
        "boxes": [s["boxes"] for s in batch],
        "class_ids": [s["class_ids"] for s in batch],
        "image_paths": [s["image_path"] for s in batch],
    }
