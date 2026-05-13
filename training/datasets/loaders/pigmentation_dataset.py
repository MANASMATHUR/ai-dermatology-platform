"""pigmentation_dataset.py — Classification/detection dataset for pigmentation analysis."""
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
        raise ImportError("PyTorch is required. pip install torch") from exc


class PigmentationDataset:
    """
    Image classification dataset for pigmentation types.
    Expects ImageFolder-style layout: root/class_name/image.jpg
    Raises FileNotFoundError with actionable messages if data is missing.
    """

    def __init__(
        self,
        root_dir: str,
        image_size: int = 224,
        transform: Callable | None = None,
        classes: list[str] | None = None,
    ):
        _require_torch()

        root = Path(root_dir)
        if not root.exists():
            raise FileNotFoundError(
                f"Pigmentation dataset directory not found: {root_dir}\n"
                "Expected ImageFolder layout: root/class_name/image.jpg"
            )

        self.classes = classes or sorted([d.name for d in root.iterdir() if d.is_dir()])
        if not self.classes:
            raise ValueError(f"No class subdirectories found in {root_dir}")

        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples: list[tuple[Path, int]] = []

        for cls_name in self.classes:
            cls_dir = root / cls_name
            if not cls_dir.is_dir():
                continue
            for img_path in cls_dir.glob("*"):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    self.samples.append((img_path, self.class_to_idx[cls_name]))

        if not self.samples:
            raise ValueError(f"No images found in {root_dir}. Check directory structure.")

        self.image_size = image_size
        self.transform = transform
        logger.info("PigmentationDataset: %d samples, %d classes", len(self.samples), len(self.classes))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import cv2
        import numpy as np

        img_path, label = self.samples[idx]
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size))

        sample = {"image": image, "label": label, "image_path": str(img_path)}

        if self.transform:
            augmented = self.transform(image=image)
            sample["image"] = augmented["image"]

        return sample

    def get_class_weights(self):
        """Compute inverse-frequency class weights for imbalanced datasets."""
        import numpy as np
        import torch

        counts = [0] * len(self.classes)
        for _, label in self.samples:
            counts[label] += 1
        counts_arr = np.array(counts, dtype=np.float32)
        weights = 1.0 / (counts_arr + 1e-6)
        weights = weights / weights.sum() * len(self.classes)
        return torch.tensor(weights, dtype=torch.float32)
