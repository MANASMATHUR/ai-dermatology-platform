"""retention_policy_service.py — TTL and cleanup policy helpers."""
from __future__ import annotations
import time

# Retention TTLs in seconds
RETENTION_POLICIES: dict[str, int] = {
    "images":     90 * 86400,   # 90 days
    "videos":     30 * 86400,   # 30 days
    "3d_scans":   90 * 86400,   # 90 days
    "documents":  365 * 86400,  # 1 year
    "depth_maps": 90 * 86400,
    "meshes":     90 * 86400,
    "point_clouds": 90 * 86400,
    "temp":       1 * 86400,    # 1 day
}


def get_ttl(category: str) -> int:
    """Return TTL in seconds for a given upload category."""
    return RETENTION_POLICIES.get(category, 90 * 86400)


def is_expired(created_at: float, category: str) -> bool:
    """Return True if the file has exceeded its retention TTL."""
    return (time.time() - created_at) > get_ttl(category)


def expiry_timestamp(category: str) -> float:
    """Return the Unix timestamp at which a file uploaded now would expire."""
    return time.time() + get_ttl(category)
