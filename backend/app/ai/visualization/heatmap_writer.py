"""Write heatmaps (BGR) to disk."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from backend.app.ai.utils.image_io import write_png_bgr


def write_heatmap_png(path: Path, heat_u8: np.ndarray) -> str | None:
    if heat_u8 is None or heat_u8.size == 0:
        return None
    if heat_u8.ndim == 2:
        color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    else:
        color = heat_u8
    return str(path.resolve()) if write_png_bgr(path, color) else None
