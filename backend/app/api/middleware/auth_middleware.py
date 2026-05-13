"""auth_middleware.py — JWT auth dependencies (uses real jose JWT verification)."""
from __future__ import annotations
import logging
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from backend.app.core.security import decode_token

logger = logging.getLogger("api.auth")

_bearer = HTTPBearer(auto_error=False)


def optional_auth(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict | None:
    """Optional JWT auth — returns payload or None."""
    if credentials is None:
        return None
    try:
        return decode_token(credentials.credentials)
    except Exception as exc:
        logger.warning("Auth token invalid: %s", exc)
        return None


def require_auth(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict:
    """Mandatory JWT auth — raises 401 if missing or invalid."""
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    try:
        return decode_token(credentials.credentials)
    except Exception as exc:
        logger.warning("Auth failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
