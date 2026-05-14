"""LAB-aware lighting proxies (dynamic range friendly for darker skin tones)."""
from __future__ import annotations

import numpy as np


def lighting_metrics(gray_f32: np.ndarray) -> dict:
    g = gray_f32.ravel()
    p5 = float(np.percentile(g, 5))
    p95 = float(np.percentile(g, 95))
    mean_b = float(np.mean(g))
    spread = float(max(1.0, p95 - p5))
    too_dark = bool(p95 < 20.0 and spread < 26.0 and mean_b < 32.0)
    overexposed = bool((p5 > 249.0 and spread < 20.0) or mean_b > 253.0)
    mid = 0.5 * (p5 + p95)
    comfort = int(max(0, min(100, round(100.0 - min(abs(mid - 105.0), 120.0) / 120.0 * 45.0 + min(28.0, (spread / 85.0) * 28.0)))))
    return {
        "mean_0_255": round(mean_b, 2),
        "p5": round(p5, 2),
        "p95": round(p95, 2),
        "spread": round(spread, 2),
        "comfort_0_100": comfort,
        "too_dark": too_dark,
        "overexposed": overexposed,
    }
