"""Validate on-disk datasets; write ``validation_report.json``."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from backend.app.ai.config.model_paths import datasets_dir, repo_root
from backend.app.ai.utils.errors import AIUserError
from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("dataset_validator")


def _safe_rel(p: Path) -> str:
    try:
        return str(p.relative_to(repo_root()))
    except ValueError:
        return str(p)


@dataclass
class TaskReport:
    task: str
    missing_labels: list[str] = field(default_factory=list)
    unreadable_images: list[str] = field(default_factory=list)
    size_issues: list[str] = field(default_factory=list)
    mask_alignment_issues: list[str] = field(default_factory=list)


def _check_image(path: Path, max_side: int = 8192) -> str | None:
    data = path.read_bytes()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return "unreadable"
    if len(img.shape) >= 2 and max(img.shape[0], img.shape[1]) > max_side:
        return "too_large"
    return None


def validate_acne() -> TaskReport:
    rep = TaskReport("acne")
    root = datasets_dir() / "raw" / "acne"
    img_dir, lbl_dir = root / "images", root / "labels"
    if not img_dir.is_dir():
        raise AIUserError(f"Missing directory: {_safe_rel(img_dir)}")
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        err = _check_image(img)
        if err:
            rep.unreadable_images.append(f"{img.name}:{err}")
        lbl = lbl_dir / f"{img.stem}.txt"
        if not lbl.is_file():
            rep.missing_labels.append(img.name)
    return rep


def validate_segmentation() -> TaskReport:
    rep = TaskReport("skin_segmentation")
    root = datasets_dir() / "raw" / "skin_segmentation"
    img_dir, m_dir = root / "images", root / "masks"
    if not img_dir.is_dir():
        raise AIUserError(f"Missing directory: {_safe_rel(img_dir)}")
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        err = _check_image(img)
        if err:
            rep.unreadable_images.append(f"{img.name}:{err}")
        mpath = m_dir / f"{img.stem}.png"
        if not mpath.is_file():
            rep.missing_labels.append(img.name)
            continue
        merr = _check_image(mpath)
        if merr:
            rep.unreadable_images.append(f"{mpath.name}:{merr}")
            continue
        data_i = img.read_bytes()
        data_m = mpath.read_bytes()
        im = cv2.imdecode(np.frombuffer(data_i, dtype=np.uint8), cv2.IMREAD_COLOR)
        mk = cv2.imdecode(np.frombuffer(data_m, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            continue
        if im.shape[:2] != mk.shape[:2]:
            rep.mask_alignment_issues.append(f"{img.name}: shape_mismatch")
    return rep


def run_all(out_path: Path | None = None) -> dict:
    out_path = out_path or (datasets_dir() / "processed" / "validation_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reports: dict[str, dict] = {}
    for name, fn in (("acne", validate_acne), ("skin_segmentation", validate_segmentation)):
        try:
            r = fn()
            reports[name] = {
                "missing_labels": r.missing_labels[:500],
                "unreadable_images": r.unreadable_images[:500],
                "size_issues": r.size_issues,
                "mask_alignment_issues": r.mask_alignment_issues[:500],
            }
        except AIUserError as exc:
            reports[name] = {"error": str(exc)}
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    logger.info("validation_report_written path=%s", out_path.name)
    return reports


def main() -> None:
    p = argparse.ArgumentParser(description="Validate GlowUp AI datasets")
    p.add_argument("--out", type=str, default="", help="Output JSON path")
    args = p.parse_args()
    out = Path(args.out) if args.out else None
    run_all(out)


if __name__ == "__main__":
    main()
