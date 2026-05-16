"""segmentation_dataset.py — Image+mask segmentation dataset loader."""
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


class SegmentationDataset:
    """
    Image + mask segmentation dataset.
    Expects paired image/mask files with matching stems.
    Raises FileNotFoundError with actionable messages if data is missing.
    """

    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        image_size: int = 512,
        num_classes: int = 8,
        transform: Callable | None = None,
    ):
        img_path = Path(images_dir)
        msk_path = Path(masks_dir)

        if not img_path.exists():
            raise FileNotFoundError(
                f"Segmentation images directory not found: {images_dir}\n"
                "Set 'dataset.train_images_dir' in segmentation.yaml"
            )
        if not msk_path.exists():
            raise FileNotFoundError(
                f"Segmentation masks directory not found: {masks_dir}\n"
                "Set 'dataset.train_masks_dir' in segmentation.yaml"
            )

        _require_torch()

        self.image_paths = sorted(
            list(img_path.glob("*.jpg")) + list(img_path.glob("*.png")) + list(img_path.glob("*.jpeg"))
        )
        if not self.image_paths:
            raise ValueError(f"No images found in {images_dir}")

        self.masks_dir = msk_path
        self.image_size = image_size
        self.num_classes = num_classes
        self.transform = transform
        logger.info("SegmentationDataset: %d samples", len(self.image_paths))

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import cv2
        import numpy as np

        img_path = self.image_paths[idx]
        mask_path = self.masks_dir / (img_path.stem + ".png")

        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size))

        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        else:
            mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
            logger.warning("Mask not found for %s, using empty mask", img_path.name)

        sample = {"image": image, "mask": mask, "image_path": str(img_path)}

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            sample["image"] = augmented["image"]
            sample["mask"] = augmented["mask"]

        return sample


def build_segmentation_dataloaders(config: dict[str, Any]):
    """Build train/val DataLoaders from segmentation config."""
    torch, _ = _require_torch()
    from torch.utils.data import DataLoader, random_split

    ds_cfg = config["dataset"]
    train_images = ds_cfg.get("train_images_dir", "")
    train_masks = ds_cfg.get("train_masks_dir", "")

    if not train_images or not train_masks:
        raise ValueError(
            "dataset.train_images_dir and dataset.train_masks_dir must be set in segmentation.yaml"
        )

    full_dataset = SegmentationDataset(
        images_dir=train_images,
        masks_dir=train_masks,
        image_size=ds_cfg.get("image_size", 512),
        num_classes=len(ds_cfg.get("classes", [])) or 8,
    )

    val_images = ds_cfg.get("val_images_dir", "")
    val_masks = ds_cfg.get("val_masks_dir", "")

    if val_images and val_masks:
        val_dataset = SegmentationDataset(images_dir=val_images, masks_dir=val_masks, image_size=ds_cfg.get("image_size", 512))
        train_dataset = full_dataset
    else:
        val_split = ds_cfg.get("val_split", 0.2)
        val_size = max(1, int(len(full_dataset) * val_split))
        train_size = len(full_dataset) - val_size
        seed = config.get("experiment", {}).get("seed", 42)
        generator = torch.Generator().manual_seed(seed)
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size], generator=generator)

    batch_size = config.get("training", {}).get("batch_size", 8)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader
