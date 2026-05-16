"""Shared postprocessing helpers for masks, heatmaps, and public artifact URLs."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from backend.app.ai.config.model_paths import repo_root
from backend.app.ai.visualization.heatmap_writer import write_heatmap_png
from backend.app.ai.visualization.mask_writer import write_mask_png


def binary_mask(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    if mask is None or mask.size == 0:
        raise ValueError("empty_mask")
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    return ((mask > threshold).astype(np.uint8) * 255)


def clean_mask(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    out = binary_mask(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)


def safe_artifact_url(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path).resolve()
    root = repo_root().resolve()
    try:
        rel = p.relative_to(root)
    except ValueError:
        return None
    return "/" + rel.as_posix()


def write_mask_artifact(scan_dir: Path, name: str, mask: np.ndarray) -> str | None:
    return safe_artifact_url(write_mask_png(scan_dir / f"{name}.png", binary_mask(mask)))


def write_heatmap_artifact(scan_dir: Path, name: str, heat: np.ndarray) -> str | None:
    if heat.ndim == 3:
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2GRAY)
    heat = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return safe_artifact_url(write_heatmap_png(scan_dir / f"{name}.png", heat))
