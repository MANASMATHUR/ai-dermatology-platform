"""inflammation_detector.py — Proxy inflammation indicator from redness + texture signals."""
from __future__ import annotations
import logging
from typing import Any
import numpy as np
from .redness_map import analyze_redness

logger = logging.getLogger(__name__)


def detect_inflammation(
    image_bgr: np.ndarray,
    skin_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Combine redness score and local variance to estimate inflammation likelihood.
    Returns JSON-safe dict. Not a medical diagnosis.
    """
    redness = analyze_redness(image_bgr, skin_mask)
    if redness.get("redness_score") is None:
        return {**redness, "inflammation_likelihood": None}

    try:
        gray = __import__("cv2").cvtColor(image_bgr, __import__("cv2").COLOR_BGR2GRAY).astype(np.float32)
        local_var = float(np.var(gray))
        # Heuristic: high redness + high local variance → higher inflammation proxy
        r = redness["redness_score"]
        var_norm = float(np.clip(local_var / 2000.0, 0.0, 1.0))
        inflammation_likelihood = round(0.7 * r + 0.3 * var_norm, 4)

        return {
            **redness,
            "inflammation_likelihood": inflammation_likelihood,
            "disclaimer": "AI-estimated visual indicator — not a clinical diagnosis.",
        }
    except Exception as exc:
        logger.exception("Inflammation detection failed")
        return {**redness, "inflammation_likelihood": None, "error": str(exc)}
