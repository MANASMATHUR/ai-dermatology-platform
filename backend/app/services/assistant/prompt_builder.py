"""Safe prompt/context builders for optional assistant LLM providers."""
from __future__ import annotations

from typing import Any


def compact_context(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "skin_profile": payload.get("skin_profile") or {},
        "latest_scan": payload.get("latest_scan") or {},
        "latest_scan_id": payload.get("latest_scan_id"),
        "shelf_items": payload.get("shelf_items") or [],
        "routine_items": payload.get("routine_items") or [],
        "product_context": payload.get("product_context") or {},
    }


def build_safe_prompt(payload: dict[str, Any]) -> str:
    context = compact_context(payload)
    return (
        "You are GlowUp's skincare assistant. Give concise, practical skincare guidance. "
        "Do not diagnose, do not prescribe, do not claim cures, and do not invent ingredients. "
        "Use the provided context only.\n"
        f"Context: {context}\n"
        f"User question: {payload.get('message')}"
    )

