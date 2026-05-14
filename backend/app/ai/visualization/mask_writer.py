"""Write binary / soft masks to disk."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from backend.app.ai.utils.image_io import write_png_bgr


def write_mask_png(path: Path, mask_u8: np.ndarray) -> str | None:
    if mask_u8 is None or mask_u8.size == 0:
        return None
    vis = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR) if mask_u8.ndim == 2 else mask_u8
    ok = write_png_bgr(path, vis)
    return str(path.resolve()) if ok else None
