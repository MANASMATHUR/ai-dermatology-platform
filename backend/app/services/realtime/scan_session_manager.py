"""scan_session_manager.py — Redis-backed (with in-memory fallback) scan session state."""
from __future__ import annotations
import json
import logging
import time
import uuid
from typing import Any

logger = logging.getLogger(__name__)

# In-memory fallback store when Redis is unavailable
_MEMORY_STORE: dict[str, dict[str, Any]] = {}
SESSION_TTL_SECONDS = 600  # 10 minutes


def _get_redis():
    """Return a Redis client or None if unavailable."""
    try:
        import redis
        from backend.app.core.config import settings
        r = redis.from_url(settings.REDIS_URL, socket_connect_timeout=1, socket_timeout=1)
        r.ping()
        return r
    except Exception:
        return None


def create_session(user_id: str | None = None, angles: list[str] | None = None) -> dict[str, Any]:
    """Create a new scan session. Returns session dict with session_id."""
    from .capture_guidance import CAPTURE_ANGLES, CaptureSession
    session_id = str(uuid.uuid4())
    session = {
        "session_id": session_id,
        "user_id": user_id,
        "created_at": time.time(),
        "frame_index": 0,
        "capture": CaptureSession(required_angles=angles or list(CAPTURE_ANGLES)).to_dict(),
        "frames_processed": 0,
        "status": "active",
    }
    _save_session(session_id, session)
    logger.info("Scan session created: %s", session_id)
    return session


def get_session(session_id: str) -> dict[str, Any] | None:
    """Retrieve session by ID. Returns None if not found or expired."""
    r = _get_redis()
    if r:
        try:
            raw = r.get(f"scan_session:{session_id}")
            if raw:
                return json.loads(raw)
        except Exception as exc:
            logger.warning("Redis get failed, using memory: %s", exc)
    return _MEMORY_STORE.get(session_id)


def update_session(session_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
    """Merge updates into an existing session."""
    session = get_session(session_id)
    if session is None:
        return None
    session.update(updates)
    _save_session(session_id, session)
    return session


def close_session(session_id: str) -> None:
    """Mark session as closed and remove from store."""
    r = _get_redis()
    if r:
        try:
            r.delete(f"scan_session:{session_id}")
        except Exception:
            pass
    _MEMORY_STORE.pop(session_id, None)
    logger.info("Scan session closed: %s", session_id)


def _save_session(session_id: str, session: dict[str, Any]) -> None:
    r = _get_redis()
    if r:
        try:
            r.setex(f"scan_session:{session_id}", SESSION_TTL_SECONDS, json.dumps(session))
            return
        except Exception as exc:
            logger.warning("Redis save failed, using memory: %s", exc)
    _MEMORY_STORE[session_id] = session
