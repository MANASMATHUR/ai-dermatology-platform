"""storage_cleanup_service.py — Delete expired local files based on retention policy."""
from __future__ import annotations
import logging
import os
import time

from backend.app.core.config import settings
from backend.app.services.storage.retention_policy_service import get_ttl

logger = logging.getLogger("storage.cleanup")

# Map subdir names to retention category keys
_SUBDIR_CATEGORY: dict[str, str] = {
    "images":       "images",
    "videos":       "videos",
    "3d_scans":     "3d_scans",
    "documents":    "documents",
    "depth_maps":   "depth_maps",
    "meshes":       "meshes",
    "point_clouds": "point_clouds",
}


def cleanup_expired_local_files(dry_run: bool = False) -> dict[str, int]:
    """
    Walk UPLOAD_DIR and processed dirs, delete files older than their TTL.
    Returns counts per category.
    """
    base = os.path.realpath(settings.UPLOAD_DIR)
    processed_base = os.path.realpath(
        os.path.join(os.path.dirname(base), "processed")
    )
    counts: dict[str, int] = {}
    now = time.time()

    for root_dir in (base, processed_base):
        if not os.path.isdir(root_dir):
            continue
        for subdir in os.listdir(root_dir):
            subdir_path = os.path.join(root_dir, subdir)
            if not os.path.isdir(subdir_path):
                continue
            category = _SUBDIR_CATEGORY.get(subdir, subdir)
            ttl = get_ttl(category)
            deleted = 0
            for fname in os.listdir(subdir_path):
                if fname == ".gitkeep":
                    continue
                fpath = os.path.join(subdir_path, fname)
                if not os.path.isfile(fpath):
                    continue
                age = now - os.path.getmtime(fpath)
                if age > ttl:
                    if not dry_run:
                        try:
                            os.remove(fpath)
                        except OSError as exc:
                            logger.warning("Could not delete %s: %s", fpath, exc)
                            continue
                    logger.info("Cleanup %s: %s (age=%.0fs)", "DRY" if dry_run else "DEL", fpath, age)
                    deleted += 1
            if deleted:
                counts[category] = counts.get(category, 0) + deleted

    return counts
