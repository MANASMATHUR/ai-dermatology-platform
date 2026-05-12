"""scan_history.py — Scan history, progress, and recommendation history REST endpoints."""
from __future__ import annotations
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.app.api.middleware.auth_middleware import optional_auth
from backend.app.services.storage import report_storage_service as rss

logger = logging.getLogger("api.scan_history")
router = APIRouter(prefix="/api/v1/history", tags=["scan-history"])


def _require_user(user_id: str | None, auth: dict | None) -> str:
    """Resolve user_id from path param or auth token. Raises 400 if missing."""
    uid = user_id or (auth or {}).get("sub")
    if not uid or uid == "anonymous":
        raise HTTPException(status_code=400, detail="user_id is required")
    return uid


@router.get(
    "/{user_id}/scans",
    summary="Get paginated scan reports for a user",
)
async def get_user_scans(
    user_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    skip: int = Query(default=0, ge=0),
    auth: dict | None = Depends(optional_auth),
):
    """Return paginated scan analysis reports for a user, newest first."""
    uid = _require_user(user_id, auth)
    reports = await rss.get_user_reports(uid, limit=limit, skip=skip)
    return {"user_id": uid, "count": len(reports), "skip": skip, "limit": limit, "reports": reports}


@router.get(
    "/{user_id}/progress",
    summary="Get longitudinal skin progress timeline",
)
async def get_skin_progress(
    user_id: str,
    limit: int = Query(default=30, ge=1, le=100),
    auth: dict | None = Depends(optional_auth),
):
    """
    Return a time-ordered list of key skin scores for progress charting.
    Suitable for frontend trend graphs.
    """
    uid = _require_user(user_id, auth)
    timeline = await rss.get_skin_progress(uid, limit=limit)
    return {
        "user_id": uid,
        "count": len(timeline),
        "timeline": timeline,
        "disclaimer": "AI-estimated visual indicators — not a clinical diagnosis.",
    }


@router.get(
    "/{user_id}/recommendations",
    summary="Get recommendation history for a user",
)
async def get_recommendation_history(
    user_id: str,
    limit: int = Query(default=10, ge=1, le=50),
    auth: dict | None = Depends(optional_auth),
):
    uid = _require_user(user_id, auth)
    history = await rss.get_recommendation_history(uid, limit=limit)
    return {"user_id": uid, "count": len(history), "recommendations": history}


@router.get(
    "/report/{request_id}",
    summary="Get a single scan report by request_id",
)
async def get_report(
    request_id: str,
    auth: dict | None = Depends(optional_auth),
):
    report = await rss.get_report(request_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Report not found: {request_id}")
    return report


@router.delete(
    "/report/{request_id}",
    summary="Delete a scan report",
)
async def delete_report(
    request_id: str,
    auth: dict | None = Depends(optional_auth),
):
    deleted = await rss.delete_report(request_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Report not found or already deleted: {request_id}")
    return {"deleted": True, "request_id": request_id}
