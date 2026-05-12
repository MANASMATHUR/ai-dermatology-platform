"""segmentation_postprocess.py — Post-processing utilities for segmentation masks."""
from __future__ import annotations
import logging
from typing import Any
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def postprocess_mask(
    raw_mask: np.ndarray,
    min_area: int = 200,
    morph_kernel_size: int = 5,
) -> np.ndarray:
    """
    Clean a binary segmentation mask:
    - Morphological close to fill small holes
    - Remove small connected components below min_area
    """
    if raw_mask is None or raw_mask.size == 0:
        return raw_mask

    mask = (raw_mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Remove small components
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for label in range(1, n_labels):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == label] = 255

    return clean


def mask_to_summary(mask: np.ndarray, label: str = "skin") -> dict[str, Any]:
    """Convert a binary mask to a JSON-safe summary dict."""
    if mask is None or mask.size == 0:
        return {"label": label, "pixel_count": 0, "coverage_pct": 0.0}

    total = mask.size
    covered = int(np.sum(mask > 0))
    return {
        "label": label,
        "pixel_count": covered,
        "coverage_pct": round(covered / max(total, 1) * 100, 2),
    }
