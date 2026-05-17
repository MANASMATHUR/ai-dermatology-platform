"""Augmentations — optional Albumentations; safe no-op if unavailable."""
from __future__ import annotations

from typing import Any

import numpy as np

from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("augmentations")


def train_augmentation(image_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        import albumentations as A

        tfm = A.Compose([A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=0.2)])
        out = tfm(image=image_bgr)["image"]
        return out, {"augmentation": "albumentations"}
    except Exception:
        logger.debug("albumentations_unavailable")
        return image_bgr, {"augmentation": "none"}
