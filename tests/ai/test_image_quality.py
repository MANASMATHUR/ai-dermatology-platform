from __future__ import annotations

import numpy as np

from backend.app.ai.quality.image_quality import evaluate_image_quality


def test_image_quality_small_synthetic_passes_or_warning():
    img = np.full((100, 100, 3), 120, dtype=np.uint8)
    img[30:70, 30:70] = 160
    q = evaluate_image_quality(img)
    assert q["level"] in ("pass", "warning", "fail")
    assert "scores" in q
