"""skin_condition_summary.py — Generate a plain-language summary of skin indicators."""
from __future__ import annotations
from typing import Any


def _score(d: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)) and v == v:
            return float(v)
    return None


def _level(score: float | None, low: float = 0.3, high: float = 0.6) -> str:
    if score is None:
        return "unknown"
    if score < low:
        return "low"
    if score < high:
        return "moderate"
    return "high"


def generate_summary(merged: dict[str, Any]) -> dict[str, Any]:
    """
    Produce a concise, plain-language skin condition summary from merged indicators.

    Args:
        merged: Output of visual_indicator_merger.merge_indicators().

    Returns:
        JSON-safe dict with summary text and per-indicator levels.
    """
    ind = merged.get("indicators", {})
    acne = ind.get("acne", {})
    pig = ind.get("pigmentation", {})
    aging = ind.get("aging", {})
    redness = ind.get("redness", {})
    texture = ind.get("texture", {})
    glow = ind.get("glow", {})

    acne_lvl = _level(_score(acne, "severity_score", "acne_score"))
    pig_lvl = _level(_score(pig, "pigmentation_score"))
    aging_lvl = _level(_score(aging, "aging_score", "overall_aging_score"))
    redness_lvl = _level(_score(redness, "redness_score"))
    texture_lvl = _level(_score(texture, "texture_score"))
    glow_val = _score(glow, "glow_score")

    lines: list[str] = []
    if acne_lvl in ("moderate", "high"):
        lines.append(f"Acne-like visual indicators: {acne_lvl}.")
    if pig_lvl in ("moderate", "high"):
        lines.append(f"Pigmentation irregularity: {pig_lvl}.")
    if aging_lvl in ("moderate", "high"):
        lines.append(f"Aging visual indicators: {aging_lvl}.")
    if redness_lvl in ("moderate", "high"):
        lines.append(f"Redness/inflammation-like indicators: {redness_lvl}.")
    if texture_lvl == "low":
        lines.append("Skin texture appears rough.")
    if glow_val is not None and glow_val < 0.4:
        lines.append("Glow score is low — skin may appear dull.")

    if not lines:
        lines.append("No significant visual indicators detected.")

    return {
        "summary": " ".join(lines),
        "levels": {
            "acne": acne_lvl,
            "pigmentation": pig_lvl,
            "aging": aging_lvl,
            "redness": redness_lvl,
            "texture": texture_lvl,
            "glow_score": round(glow_val, 3) if glow_val is not None else None,
        },
        "disclaimer": (
            "AI-estimated visual indicators — not a medical diagnosis. "
            "Consult a dermatologist for persistent, severe, or worsening symptoms."
        ),
    }
