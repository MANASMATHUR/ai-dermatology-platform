"""Decode / encode helpers (BGR uint8)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image_bgr(path: str | Path) -> np.ndarray | None:
    p = Path(path)
    if not p.is_file():
        return None
    data = p.read_bytes()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img if img is not None and img.size else None


def write_png_bgr(path: str | Path, image_bgr: np.ndarray) -> bool:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        return False
    path.write_bytes(buf.tobytes())
    return True
