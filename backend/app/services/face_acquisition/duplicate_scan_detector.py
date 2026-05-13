"""duplicate_scan_detector.py — Perceptual hash-based duplicate scan detection."""
from __future__ import annotations
import hashlib
from typing import Any
import cv2
import numpy as np


def compute_phash(image_bgr: np.ndarray, hash_size: int = 16) -> str | None:
    """
    Compute a difference hash (dHash) of the image.
    dHash captures horizontal gradient structure, making it robust to
    brightness/contrast differences while distinguishing structurally
    different images.

    Returns hex string or None on failure.
    """
    if image_bgr is None or image_bgr.size == 0:
        return None
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Resize to (hash_size+1) x hash_size to compute horizontal differences
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    # Difference between adjacent columns
    diff = small[:, 1:] > small[:, :-1]  # shape: (hash_size, hash_size)
    bits = diff.flatten()
    packed = np.packbits(bits)
    return hashlib.sha1(packed.tobytes()).hexdigest()


def hamming_distance(hash1: str, hash2: str) -> int:
    """Compute bit-level Hamming distance between two hex hashes."""
    if len(hash1) != len(hash2):
        return 999
    b1 = bin(int(hash1, 16))[2:].zfill(len(hash1) * 4)
    b2 = bin(int(hash2, 16))[2:].zfill(len(hash2) * 4)
    return sum(c1 != c2 for c1, c2 in zip(b1, b2))


def is_duplicate(
    image_bgr: np.ndarray,
    known_hashes: list[str],
    threshold: int = 10,
) -> dict[str, Any]:
    """
    Check if image is a near-duplicate of any known scan.

    Args:
        image_bgr: New frame/image.
        known_hashes: List of previously stored phashes.
        threshold: Max Hamming distance to consider duplicate (lower = stricter).

    Returns:
        JSON-safe dict with duplicate flag and matched hash.
    """
    current_hash = compute_phash(image_bgr)
    if current_hash is None:
        return {"duplicate": False, "hash": None, "error": "hash_failed"}

    for known in known_hashes:
        dist = hamming_distance(current_hash, known)
        if dist <= threshold:
            return {
                "duplicate": True,
                "hash": current_hash,
                "matched_hash": known,
                "hamming_distance": dist,
            }

    return {"duplicate": False, "hash": current_hash, "hamming_distance": None}
