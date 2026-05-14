"""Merge per-module outputs into summary block."""
from __future__ import annotations

from typing import Any


def merge_summary(parts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    acne = parts.get("acne") or {}
    pig = parts.get("pigmentation") or {}
    aging = parts.get("aging") or {}
    tone = parts.get("skin_tone") or {}
    skin = parts.get("skin") or {}

    scores: list[int] = []
    if isinstance(acne.get("severity"), dict) and "overall_visual_proxy_0_100" in acne["severity"]:
        scores.append(int(acne["severity"]["overall_visual_proxy_0_100"]))
    if isinstance(pig.get("indicators"), dict):
        u = pig["indicators"].get("uneven_luminance_proxy")
        if isinstance(u, (int, float)):
            scores.append(int(max(0, min(100, float(u) * 40))))
    if isinstance(aging.get("fine_line_proxy_0_100"), int):
        scores.append(int(aging["fine_line_proxy_0_100"]))
    overall = int(round(sum(scores) / max(1, len(scores)))) if scores else 50

    concerns: list[str] = []
    if acne.get("model_status") == "model_not_loaded":
        concerns.append("acne_model_not_loaded")
    if pig.get("model_status") == "model_not_loaded":
        concerns.append("pigmentation_model_not_loaded")
    if skin.get("model_status") == "model_not_loaded":
        concerns.append("segmentation_classical_fallback")

    conf = float(tone.get("confidence", 0.5)) if isinstance(tone, dict) else 0.5
    return {
        "overall_skin_score": int(max(0, min(100, 100 - overall // 2))),
        "primary_concerns": concerns[:5],
        "confidence": round(conf, 3),
        "explanation": "Composite of AI-estimated visual proxies across modules; missing deep models reduce specificity.",
    }
