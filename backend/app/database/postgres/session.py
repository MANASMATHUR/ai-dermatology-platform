"""session.py — SQLAlchemy session and Base for PostgreSQL models."""
from __future__ import annotations
from sqlalchemy.orm import DeclarativeBase

from backend.app.db.postgres import get_db, get_session_factory, ping

# Re-export for convenience
__all__ = ["Base", "get_db", "get_session_factory", "ping"]


class Base(DeclarativeBase):
    """Declarative base for all PostgreSQL ORM models."""
    pass
