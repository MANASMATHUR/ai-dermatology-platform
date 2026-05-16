"""Shared classical CV utilities for visual-indicator analysis."""
from __future__ import annotations

import cv2
import numpy as np


def masked_values(channel: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = channel[mask > 0]
    return vals if vals.size else np.asarray([], dtype=channel.dtype)


def area_ratio(mask: np.ndarray, base_mask: np.ndarray) -> float:
    denom = max(int(np.sum(base_mask > 0)), 1)
    return float(np.sum((mask > 0) & (base_mask > 0)) / denom)


def region_scores_from_mask(mask: np.ndarray, regions: dict[str, np.ndarray]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for name, region in regions.items():
        denom = max(int(np.sum(region > 0)), 1)
        scores[name] = round(float(np.sum((mask > 0) & (region > 0)) / denom), 4)
    return scores


def empty_mask_like(image_bgr: np.ndarray) -> np.ndarray:
    return np.zeros(image_bgr.shape[:2], dtype=np.uint8)


def lab_channels(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    return lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
