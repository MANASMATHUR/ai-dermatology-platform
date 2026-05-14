#!/usr/bin/env python3
"""Run SkinScanPipeline on a local image path; print JSON to stdout."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.ai.config.model_paths import generated_scans_dir  # noqa: E402
from backend.app.ai.face.face_detector import (  # noqa: E402
    gather_face_detection_debug,
    write_face_debug_image,
)
from backend.app.ai.pipelines.skin_scan_pipeline import SkinScanPipeline  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("image", type=str)
    p.add_argument("--scan-id", type=str, default="local_test")
    p.add_argument("--debug", action="store_true", help="stderr diagnostics + debug_face_detection.jpg")
    p.add_argument(
        "--allow-no-face",
        action="store_true",
        help="Local only: bypass face_not_visible quality hard-fail (metadata allow_no_face).",
    )
    args = p.parse_args()
    data = Path(args.image).read_bytes()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        print(json.dumps({"error": "decode_failed"}))
        raise SystemExit(1)

    if args.debug:
        scan_dir = generated_scans_dir(args.scan_id)
        dbg = gather_face_detection_debug(img)
        print("=== FACE DEBUG ===", file=sys.stderr)
        print(json.dumps(dbg, indent=2, default=str), file=sys.stderr)
        det = dbg.get("detection") or {}
        write_face_debug_image(img, det, scan_dir / "debug_face_detection.jpg")
        print(f"debug_image={scan_dir / 'debug_face_detection.jpg'}", file=sys.stderr)

    meta: dict = {}
    if args.allow_no_face:
        meta["allow_no_face"] = True

    out = SkinScanPipeline().analyze(img, user_id="local", scan_id=args.scan_id, metadata=meta)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
