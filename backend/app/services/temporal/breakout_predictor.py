"""breakout_predictor.py — Estimate breakout risk from history signals (no diagnosis)."""
from __future__ import annotations
from typing import Any

_RISK_FACTORS = {
    "stress": 0.2,
    "diet": 0.15,
    "hormonal": 0.25,
    "new product": 0.2,
    "missed routine": 0.1,
    "overuse": 0.1,
}


def estimate_breakout_risk(
    risk_signals: list[str],
    recent_acne_score: float | None = None,
) -> dict[str, Any]:
    """
    Estimate breakout risk from user-reported signals.

    Args:
        risk_signals: List of signal strings (e.g. ["stress", "new product"]).
        recent_acne_score: Most recent acne indicator score (0-1), if available.

    Returns:
        JSON-safe risk estimate dict. Never a diagnosis.
    """
    score = 0.0
    matched: list[str] = []
    for signal in risk_signals:
        s_lower = signal.lower()
        for key, weight in _RISK_FACTORS.items():
            if key in s_lower:
                score += weight
                matched.append(key)
                break

    if recent_acne_score is not None:
        score += float(recent_acne_score) * 0.3

    score = min(score, 1.0)

    if score < 0.3:
        level = "low"
    elif score < 0.6:
        level = "moderate"
    else:
        level = "high"

    return {
        "risk_score": round(score, 3),
        "risk_level": level,
        "matched_signals": matched,
        "disclaimer": (
            "AI-estimated breakout risk based on user-reported signals — not a medical prediction. "
            "Consult a dermatologist for persistent or severe acne."
        ),
    }
