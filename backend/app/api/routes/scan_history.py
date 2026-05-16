"""scan_history.py — Scan history, progress, and recommendation history REST endpoints."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.api.middleware.auth_middleware import require_auth_async
from backend.app.services.storage import report_storage_service as rss

logger = logging.getLogger("api.scan_history")
router = APIRouter(prefix="/api/v1/history", tags=["scan-history"])


def _auth_sub(auth: dict) -> str:
    sub = auth.get("sub")
    if not sub:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    return str(sub)


@router.get(
    "/{user_id}/scans",
    summary="Get paginated scan reports for a user",
)
async def get_user_scans(
    user_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    skip: int = Query(default=0, ge=0),
    auth: dict = Depends(require_auth_async),
):
    """Return paginated scan analysis reports for the authenticated user only."""
    uid = _auth_sub(auth)
    if uid != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    reports = await rss.get_user_reports(uid, limit=limit, skip=skip)
    return {"user_id": uid, "count": len(reports), "skip": skip, "limit": limit, "reports": reports}


@router.get(
    "/{user_id}/progress",
    summary="Get longitudinal skin progress timeline",
)
async def get_skin_progress(
    user_id: str,
    limit: int = Query(default=30, ge=1, le=100),
    auth: dict = Depends(require_auth_async),
):
    """
    Return a time-ordered list of key skin scores for progress charting.
    Suitable for frontend trend graphs.
    """
    uid = _auth_sub(auth)
    if uid != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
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
    auth: dict = Depends(require_auth_async),
):
    uid = _auth_sub(auth)
    if uid != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    history = await rss.get_recommendation_history(uid, limit=limit)
    return {"user_id": uid, "count": len(history), "recommendations": history}


@router.get(
    "/report/{request_id}",
    summary="Get a single scan report by request_id",
)
async def get_report(
    request_id: str,
    auth: dict = Depends(require_auth_async),
):
    report = await rss.get_report(request_id)
    if report is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
    owner = (report.get("metadata") or {}).get("user_id")
    if owner != _auth_sub(auth):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
    return report


@router.delete(
    "/report/{request_id}",
    summary="Delete a scan report",
)
async def delete_report(
    request_id: str,
    auth: dict = Depends(require_auth_async),
):
    report = await rss.get_report(request_id)
    if report is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
    owner = (report.get("metadata") or {}).get("user_id")
    if owner != _auth_sub(auth):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found.")
    deleted = await rss.delete_report(request_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not found or already deleted.")
    return {"deleted": True, "request_id": request_id}
