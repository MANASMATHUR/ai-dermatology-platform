"""auth_middleware.py — JWT auth hook (validates Bearer token structure; full verification pluggable)."""
from __future__ import annotations
import logging
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

logger = logging.getLogger("api.auth")

_bearer = HTTPBearer(auto_error=False)

# Public paths that never require auth
_PUBLIC_PATHS = {"/", "/health", "/api/v1/health", "/api/v1/status", "/api/v1/config-status", "/docs", "/openapi.json", "/redoc"}


def optional_auth(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict | None:
    """
    Optional JWT auth dependency.
    Returns decoded payload dict if a valid token is present, else None.
    Plug in real JWT verification by replacing _verify_token below.
    """
    if credentials is None:
        return None
    try:
        return _verify_token(credentials.credentials)
    except Exception as exc:
        logger.warning("Auth token invalid: %s", exc)
        return None


def require_auth(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict:
    """
    Mandatory JWT auth dependency.
    Raises 401 if token is missing or invalid.
    """
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    try:
        return _verify_token(credentials.credentials)
    except Exception as exc:
        logger.warning("Auth failed: %s", exc)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")


def _verify_token(token: str) -> dict:
    """
    Verify a JWT token. Replace this with real verification logic.

    To enable full JWT verification:
        pip install python-jose[cryptography]
        from jose import jwt
        return jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    """
    # Structural check only — real verification is a future integration point
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Not a valid JWT structure")
    # Return a minimal payload stub so routes can access user context
    return {"sub": "anonymous", "token_verified": False, "note": "JWT verification not yet configured"}
