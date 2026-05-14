"""Face bbox: MediaPipe FaceDetection → FaceMesh ROI → OpenCV Haar."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("face_detector")

# Used by image_quality for soft warning only (not a hard fail).
LOW_FACE_CONFIDENCE_THRESHOLD = 0.38


def _empty_result(
    *,
    method: str = "not_detected",
    error: str | None = "no_face",
    num_faces: int = 0,
    confidence: float = 0.0,
) -> dict[str, Any]:
    return {
        "bbox": None,
        "confidence": float(confidence),
        "method": method,
        "multi_face": False,
        "side_face_likely": False,
        "error": error,
        "num_faces": int(num_faces),
    }


def _side_aspect(bbox: list[int]) -> tuple[float, bool]:
    x1, y1, x2, y2 = bbox
    fw, fh = max(1, x2 - x1), max(1, y2 - y1)
    aspect = fw / fh
    return aspect, aspect < 0.52


def _finalize_bbox(
    bbox: list[int],
    *,
    confidence: float,
    method: str,
    num_faces: int,
    error: str | None = None,
) -> dict[str, Any]:
    aspect, side = _side_aspect(bbox)
    return {
        "bbox": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
        "confidence": float(round(max(0.0, min(1.0, confidence)), 4)),
        "method": method,
        "multi_face": num_faces > 1,
        "side_face_likely": side,
        "error": error,
        "num_faces": int(num_faces),
    }


def _try_mediapipe_face_detection(rgb: np.ndarray, w: int, h: int) -> dict[str, Any] | None:
    import mediapipe as mp

    attempts: list[tuple[int, float]] = [(1, 0.5), (0, 0.4), (1, 0.35), (0, 0.3)]
    for model_sel, min_conf in attempts:
        with mp.solutions.face_detection.FaceDetection(
            model_selection=model_sel, min_detection_confidence=min_conf
        ) as det:
            res = det.process(rgb)
        dets = res.detections or []
        if not dets:
            continue
        scored: list[tuple[list[int], float, float, int]] = []
        for d in dets:
            bb = d.location_data.relative_bounding_box
            x1 = max(0, int(bb.xmin * w))
            y1 = max(0, int(bb.ymin * h))
            x2 = min(w, int((bb.xmin + bb.width) * w))
            y2 = min(h, int((bb.ymin + bb.height) * h))
            area = float(max(0, x2 - x1) * max(0, y2 - y1))
            conf = float(d.score[0]) if d.score is not None else 0.0
            scored.append(([x1, y1, x2, y2], area, conf, len(dets)))
        scored.sort(key=lambda t: t[1], reverse=True)
        bbox, _area, conf, n = scored[0]
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        return _finalize_bbox(bbox, confidence=conf, method="mediapipe_face_detection", num_faces=n)
    return None


def _try_mediapipe_facemesh_bbox(rgb: np.ndarray, w: int, h: int) -> dict[str, Any] | None:
    import mediapipe as mp

    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=2, refine_landmarks=True) as mesh:
        res = mesh.process(rgb)
    if not res.multi_face_landmarks:
        return None
    nfaces = len(res.multi_face_landmarks)
    best_bbox: list[int] | None = None
    best_area = 0.0
    for face_lm in res.multi_face_landmarks:
        xs = [p.x * w for p in face_lm.landmark]
        ys = [p.y * h for p in face_lm.landmark]
        pad_x, pad_y = 0.02 * w, 0.02 * h
        x1 = max(0, int(min(xs) - pad_x))
        y1 = max(0, int(min(ys) - pad_y))
        x2 = min(w, int(max(xs) + pad_x))
        y2 = min(h, int(max(ys) + pad_y))
        if x2 <= x1 or y2 <= y1:
            continue
        area = float((x2 - x1) * (y2 - y1))
        if area > best_area:
            best_area = area
            best_bbox = [x1, y1, x2, y2]
    if best_bbox is None:
        return None
    # Face mesh does not expose a single confidence; use a conservative proxy.
    return _finalize_bbox(best_bbox, confidence=0.52, method="mediapipe_facemesh", num_faces=nfaces)


def _canonical_frontal_haar_path() -> str | None:
    """Expected primary path (may not exist on minimal OpenCV builds)."""
    data = getattr(cv2, "data", None)
    if data is None or not hasattr(data, "haarcascades"):
        return None
    return str(Path(str(data.haarcascades)) / "haarcascade_frontalface_default.xml")


def _haar_cascade_path(filename: str) -> str:
    """Resolve bundled Haar XML: prefer ``cv2.data.haarcascades``, then common system dirs."""
    data = getattr(cv2, "data", None)
    if data is not None and hasattr(data, "haarcascades"):
        primary = Path(str(data.haarcascades)) / filename
        if primary.is_file():
            return str(primary.resolve())
    import os

    for root in (
        "/usr/share/opencv4/haarcascades",
        "/usr/local/share/opencv4/haarcascades",
        "/usr/share/opencv/haarcascades",
    ):
        cand = Path(root) / filename
        if cand.is_file():
            return str(cand.resolve())
    return ""


def _load_cascade(xml_path: str) -> cv2.CascadeClassifier | None:
    if not xml_path or not Path(xml_path).is_file():
        return None
    cc = cv2.CascadeClassifier(xml_path)
    return None if cc.empty() else cc


def _detect_multiscale_largest(
    gray: np.ndarray, cascade: cv2.CascadeClassifier, *, min_w: int = 20, min_h: int = 20
) -> tuple[np.ndarray | None, int]:
    gh, gw = gray.shape[:2]
    min_side = max(12, min(min_w, gw // 8, gh // 8))
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(int(min_side), int(min_side)),
    )
    if faces is None or len(faces) == 0:
        return None, 0
    x, y, fw, fh = max(faces, key=lambda f: float(f[2] * f[3]))
    return np.array([[x, y, fw, fh]], dtype=faces.dtype), int(len(faces))


def _bbox_from_face_rect(x: int, y: int, fw: int, fh: int) -> list[int]:
    return [int(x), int(y), int(x + fw), int(y + fh)]


def _run_haar_fallback(image_bgr: np.ndarray, diag: dict[str, Any]) -> dict[str, Any] | None:
    """OpenCV Haar (frontal then profile). Mutates diag; always marks Haar as attempted."""
    diag["fallback_haar_used"] = True
    diag["fallback_detector_used"] = True

    frontal_xml = _haar_cascade_path("haarcascade_frontalface_default.xml")
    profile_xml = _haar_cascade_path("haarcascade_profileface.xml")
    diag["haar_cascade_path"] = frontal_xml or _canonical_frontal_haar_path()
    diag["haar_cascade_loaded"] = False
    diag["haar_num_faces"] = 0
    diag["profile_haar_used"] = False
    diag["profile_haar_num_faces"] = 0

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    frontal = _load_cascade(frontal_xml) if frontal_xml else None
    diag["haar_cascade_loaded"] = frontal is not None

    faces_arr: np.ndarray | None = None
    n_faces = 0

    if frontal is not None:
        faces_arr, n_faces = _detect_multiscale_largest(gray, frontal)
        diag["haar_num_faces"] = n_faces

    if (faces_arr is None or n_faces == 0) and profile_xml:
        profile = _load_cascade(profile_xml)
        diag["profile_haar_used"] = True
        if profile is not None:
            faces_arr, n_pf = _detect_multiscale_largest(gray, profile)
            diag["profile_haar_num_faces"] = n_pf
            if n_pf > 0 and faces_arr is not None:
                n_faces = n_pf

    if faces_arr is None or n_faces == 0:
        return None

    x, y, fw, fh = int(faces_arr[0][0]), int(faces_arr[0][1]), int(faces_arr[0][2]), int(faces_arr[0][3])
    bbox = _bbox_from_face_rect(x, y, fw, fh)
    return _finalize_bbox(bbox, confidence=0.46, method="opencv_haar", num_faces=n_faces)


def _detect_face_bbox_impl(
    image_bgr: np.ndarray, *, capture_diag: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    diag: dict[str, Any] = {
        "rgb_conversion_used": True,
        "mediapipe_installed": False,
        "mediapipe_face_detection_confidence": None,
        "mediapipe_facemesh_used": False,
        "fallback_haar_used": False,
        "fallback_detector_used": False,
        "haar_cascade_path": None,
        "haar_cascade_loaded": False,
        "haar_num_faces": 0,
        "profile_haar_used": False,
        "profile_haar_num_faces": 0,
        "failure_reason": None,
    }

    if image_bgr is None or image_bgr.size == 0:
        r = _empty_result(method="not_detected", error="empty_image")
        diag["failure_reason"] = "empty_image"
        return r, diag

    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    result: dict[str, Any] | None = None
    try:
        import mediapipe as mp  # noqa: F401

        diag["mediapipe_installed"] = True
    except ImportError:
        diag["mediapipe_installed"] = False
        mp = None  # type: ignore[assignment]

    if mp is not None:
        try:
            result = _try_mediapipe_face_detection(rgb, w, h)
            if result is not None:
                diag["mediapipe_face_detection_confidence"] = result.get("confidence")
            if result is None:
                result = _try_mediapipe_facemesh_bbox(rgb, w, h)
                if result is not None:
                    diag["mediapipe_facemesh_used"] = True
        except Exception:
            logger.exception("mediapipe_face_pipeline_failed")
            result = None

    if result is None:
        result = _run_haar_fallback(image_bgr, diag)

    if result is None:
        out = _empty_result()
        diag["failure_reason"] = "all_detectors_failed"
        return out, diag

    if capture_diag:
        diag["failure_reason"] = None
    return result, diag


def detect_face_bbox(image_bgr: np.ndarray) -> dict[str, Any]:
    """Return bbox + confidence + method; tries MediaPipe (det → mesh) then Haar."""
    result, _ = _detect_face_bbox_impl(image_bgr, capture_diag=False)
    return result


def gather_face_detection_debug(image_bgr: np.ndarray) -> dict[str, Any]:
    """Structured debug for local tooling (stderr / logs)."""
    result, diag = _detect_face_bbox_impl(image_bgr, capture_diag=True)
    fd_used = bool(diag.pop("fallback_detector_used", False))
    diag_fr = diag.pop("failure_reason", None)
    return {
        "image_shape_hw": [int(image_bgr.shape[0]), int(image_bgr.shape[1])],
        "channels": int(image_bgr.shape[2]) if image_bgr.ndim == 3 else 0,
        "color_order_declared": "BGR",
        **diag,
        "fallback_detector_used": fd_used,
        "face_bbox": result.get("bbox"),
        "detection": result,
        "final_reason_for_failure": diag_fr,
    }


def write_face_debug_image(image_bgr: np.ndarray, detection: dict[str, Any], out_path: Path | str) -> None:
    """Draw bbox + method/confidence, or NO FACE label."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    vis = image_bgr.copy()
    bbox = detection.get("bbox")
    method = str(detection.get("method") or "?")
    conf = float(detection.get("confidence") or 0.0)
    if bbox and len(bbox) == 4:
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)
        label = f"{method} conf={conf:.2f}"
        cv2.putText(vis, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
    else:
        cv2.putText(
            vis,
            "NO FACE DETECTED",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"method={method}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(out), vis)
