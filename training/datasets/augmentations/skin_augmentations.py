"""skin_augmentations.py — Skin-specific augmentation pipeline using Albumentations."""
from __future__ import annotations
from typing import Any


def build_train_transforms(config: dict[str, Any]):
    """
    Build training augmentation pipeline from config dict.
    Requires albumentations. Raises ImportError with instructions if missing.
    """
    try:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
    except ImportError as exc:
        raise ImportError(
            "albumentations is required for training augmentations. "
            "Install with: pip install albumentations"
        ) from exc

    aug_cfg = config.get("augmentation", {})
    image_size = config.get("dataset", {}).get("image_size", 512)

    transforms = []

    if aug_cfg.get("horizontal_flip", True):
        transforms.append(A.HorizontalFlip(p=0.5))

    rot = aug_cfg.get("rotation_degrees", 10)
    if rot:
        transforms.append(A.Rotate(limit=rot, p=0.5))

    brightness = aug_cfg.get("brightness_jitter", 0.2)
    contrast = aug_cfg.get("contrast_jitter", 0.2)
    saturation = aug_cfg.get("saturation_jitter", 0.2)
    hue = aug_cfg.get("hue_jitter", 0.05)
    if any([brightness, contrast, saturation, hue]):
        transforms.append(A.ColorJitter(
            brightness=brightness, contrast=contrast,
            saturation=saturation, hue=hue, p=0.5
        ))

    if aug_cfg.get("elastic_transform", False):
        transforms.append(A.ElasticTransform(p=0.3))

    if aug_cfg.get("grid_distortion", False):
        transforms.append(A.GridDistortion(p=0.3))

    if aug_cfg.get("grayscale_prob", 0):
        transforms.append(A.ToGray(p=aug_cfg["grayscale_prob"]))

    transforms += [
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ]

    return A.Compose(transforms)


def build_val_transforms(config: dict[str, Any]):
    """Validation transforms: resize + normalize only."""
    try:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
    except ImportError as exc:
        raise ImportError("albumentations is required. pip install albumentations") from exc

    image_size = config.get("dataset", {}).get("image_size", 512)
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
