"""skin_journey.py — Skin history and journey analysis API routes."""
from __future__ import annotations
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.app.api.schemas.skin_history_schema import (
    SkinHistoryAnalyzeRequest,
    ProductReactionRequest,
)

logger = logging.getLogger("api.skin_journey")
router = APIRouter(prefix="/api/v1/skin-history", tags=["skin-history"])


@router.post("/analyze", summary="Analyze full skin history")
async def analyze_skin_history(payload: SkinHistoryAnalyzeRequest) -> dict[str, Any]:
    """
    Run the full skin history analysis pipeline on user-provided history data.

    Returns AI-estimated analysis of conflicts, overuse, reactions, routine gaps,
    and dermatologist review recommendation. **Not a medical diagnosis.**
    """
    from backend.app.services.skin_history.skin_history_analyzer import analyze_skin_history

    result = analyze_skin_history(
        issues=payload.issues,
        products_used=[p.model_dump() for p in payload.products_used],
        reactions=[r.model_dump() for r in payload.reactions],
        home_remedies=payload.home_remedies,
        current_routine=[s.model_dump() for s in payload.current_routine],
        prescriptions=[p.model_dump() for p in payload.prescriptions],
        active_usage=[a.model_dump() for a in payload.active_usage],
    )
    return result


@router.get("/timeline", summary="Get skin history timeline")
async def get_timeline(
    user_id: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    """
    Return a paginated skin history timeline for a user.
    Fetches from DB if available; returns empty timeline otherwise.
    """
    from backend.app.services.temporal.skin_history_tracker import build_history_log

    # Attempt DB fetch; degrade gracefully if unavailable
    entries: list[dict[str, Any]] = []
    try:
        from backend.app.services.storage.report_storage_service import get_user_reports
        if user_id:
            reports = await get_user_reports(user_id, limit=limit, skip=0)
            entries = [
                {"date": r.get("generated_at") or r.get("date"), "issues": [], "products": [], "notes": None}
                for r in reports
            ]
    except Exception as exc:
        logger.debug("DB unavailable for timeline: %s", exc)

    timeline = build_history_log(entries)
    timeline["user_id"] = user_id
    timeline["disclaimer"] = "AI-estimated timeline based on available scan history."
    return timeline


@router.post("/product-reaction", summary="Record a product reaction")
async def record_product_reaction(payload: ProductReactionRequest) -> dict[str, Any]:
    """
    Record a product reaction and return a structured reaction record.
    **Not a medical diagnosis.**
    """
    from backend.app.services.skin_history.product_reaction_memory import record_reaction

    record = record_reaction(
        product_name=payload.product_name,
        reaction=payload.reaction,
        severity=payload.severity,
        date=payload.date,
    )
    return {"success": True, "record": record}


@router.get("/progress-summary", summary="Get AI-estimated skin progress summary")
async def get_progress_summary(
    user_id: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
) -> dict[str, Any]:
    """
    Return an AI-estimated skin progress summary from scan history.
    **Not a medical diagnosis.**
    """
    from backend.app.services.skin_history.progress_summary import generate_progress_summary

    scan_reports: list[dict[str, Any]] = []
    try:
        from backend.app.services.storage.report_storage_service import get_user_reports
        if user_id:
            scan_reports = await get_user_reports(user_id, limit=limit, skip=0)
    except Exception as exc:
        logger.debug("DB unavailable for progress summary: %s", exc)

    return generate_progress_summary(scan_reports)
