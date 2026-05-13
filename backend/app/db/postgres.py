"""postgres.py — Synchronous SQLAlchemy engine/session factory with graceful degradation."""
from __future__ import annotations
import logging
from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session

from backend.app.core.config import settings

logger = logging.getLogger("db.postgres")

_engine = None
_SessionLocal = None


def _get_engine():
    global _engine
    if _engine is None:
        if not settings.POSTGRES_URL:
            logger.warning("POSTGRES_URL not set — PostgreSQL unavailable")
            return None
        try:
            _engine = create_engine(
                settings.POSTGRES_URL,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                connect_args={"connect_timeout": 5},
            )
        except Exception as exc:
            logger.warning("PostgreSQL engine init failed: %s", exc)
    return _engine


def get_session_factory() -> sessionmaker | None:
    global _SessionLocal
    if _SessionLocal is None:
        engine = _get_engine()
        if engine is None:
            return None
        _SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    return _SessionLocal


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: yields a DB session, or raises if Postgres is not configured."""
    factory = get_session_factory()
    if factory is None:
        raise RuntimeError("PostgreSQL is not configured (POSTGRES_URL missing)")
    db = factory()
    try:
        yield db
    finally:
        db.close()


def ping() -> bool:
    engine = _get_engine()
    if engine is None:
        return False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.warning("PostgreSQL ping failed: %s", exc)
        return False
