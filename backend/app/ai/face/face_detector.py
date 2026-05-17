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
        "debug": {
            "raw_face_count": int(num_faces),
            "filtered_face_count": 0,
            "ignored_face_count": int(num_faces),
            "primary_face_bbox": None,
            "secondary_face_bboxes": [],
            "multi_face_decision_reason": error or "no_face",
        },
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


def _face_box_metrics(bbox: list[int], image_width: int, image_height: int) -> dict[str, Any]:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw = max(0, x2 - x1)
    bh = max(0, y2 - y1)
    area = bw * bh
    image_area = max(1, image_width * image_height)
    return {
        "bbox": [x1, y1, x2, y2],
        "width": bw,
        "height": bh,
        "area": area,
        "area_ratio": area / image_area,
        "aspect_ratio": bw / max(1, bh),
        "center_x": (x1 + x2) / 2.0,
        "center_y": (y1 + y2) / 2.0,
    }


def _bbox_area(bbox: list[int]) -> int:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    return max(0, x2 - x1) * max(0, y2 - y1)


def _bbox_center(bbox: list[int]) -> tuple[float, float]:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return 0.0 if union <= 0 else inter_area / union


def _is_reasonable_face_bbox(bbox: list[int], image_width: int, image_height: int) -> bool:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    width = max(0, x2 - x1)
    height = max(0, y2 - y1)
    image_area = max(1, image_width * image_height)
    area_ratio = _bbox_area(bbox) / image_area
    aspect_ratio = width / max(1, height)
    if area_ratio < 0.025:
        return False
    if width < image_width * 0.12 and height < image_height * 0.12:
        return False
    return 0.65 <= aspect_ratio <= 1.55


def _filter_haar_face_candidates(
    faces: np.ndarray,
    image_width: int,
    image_height: int,
) -> dict[str, Any]:
    raw_count = 0 if faces is None else int(len(faces))
    bboxes = [
        _bbox_from_face_rect(int(x), int(y), int(fw), int(fh))
        for x, y, fw, fh in ([] if faces is None else faces)
    ]
    valid = [
        bbox
        for bbox in bboxes
        if _is_reasonable_face_bbox(bbox, image_width, image_height)
    ]
    valid.sort(key=_bbox_area, reverse=True)

    primary = valid[0] if valid else None
    secondary: list[list[int]] = []
    if primary is not None:
        primary_area = max(1, _bbox_area(primary))
        px1, py1, px2, py2 = primary
        for bbox in valid[1:]:
            if _bbox_area(bbox) < primary_area * 0.35:
                continue
            if _bbox_iou(bbox, primary) >= 0.30:
                continue
            center_x, center_y = _bbox_center(bbox)
            if px1 <= center_x <= px2 and py1 <= center_y <= py2:
                continue
            secondary.append(bbox)

    filtered_count = 0 if primary is None else 1 + len(secondary)
    return {
        "primary_bbox": primary,
        "secondary_bboxes": secondary,
        "raw_face_count": raw_count,
        "filtered_face_count": filtered_count,
        "ignored_face_count": max(0, raw_count - filtered_count),
        "multi_face_decision_reason": "filtered_haar_candidates",
    }


def _center_inside(inner_center_bbox: list[int], outer_bbox: list[int]) -> bool:
    x1, y1, x2, y2 = inner_center_bbox
    ox1, oy1, ox2, oy2 = outer_bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return ox1 <= cx <= ox2 and oy1 <= cy <= oy2


def _score_face_candidate(candidate: dict[str, Any], image_width: int, image_height: int) -> float:
    metrics = _face_box_metrics(candidate["bbox"], image_width, image_height)
    image_cx = image_width / 2.0
    image_cy = image_height / 2.0
    center_distance = (
        ((metrics["center_x"] - image_cx) / max(1, image_width)) ** 2
        + ((metrics["center_y"] - image_cy) / max(1, image_height)) ** 2
    ) ** 0.5
    confidence = float(candidate.get("confidence") or 0.0)
    return (
        confidence * 0.45
        + min(metrics["area_ratio"] / 0.25, 1.0) * 0.35
        + max(0.0, 1.0 - center_distance * 2.0) * 0.20
    )


def _passes_primary_shape(
    candidate: dict[str, Any],
    image_width: int,
    image_height: int,
    *,
    require_strong_fallback_confidence: bool,
) -> bool:
    metrics = _face_box_metrics(candidate["bbox"], image_width, image_height)
    confidence = float(candidate.get("confidence") or 0.0)
    method = str(candidate.get("method") or "")
    is_fallback = method.startswith("opencv_haar")
    if is_fallback and require_strong_fallback_confidence and confidence < 0.55:
        return False
    if confidence < 0.30:
        return False
    if metrics["area_ratio"] < 0.025:
        return False
    if metrics["width"] < image_width * 0.12 and metrics["height"] < image_height * 0.12:
        return False
    return 0.65 <= metrics["aspect_ratio"] <= 1.55


def _resolve_face_candidates(
    candidates: list[dict[str, Any]],
    image_width: int,
    image_height: int,
    *,
    method: str,
) -> dict[str, Any]:
    raw_count = len(candidates)
    debug: dict[str, Any] = {
        "raw_face_count": raw_count,
        "filtered_face_count": 0,
        "ignored_face_count": raw_count,
        "primary_face_bbox": None,
        "secondary_face_bboxes": [],
        "multi_face_decision_reason": "no_raw_faces",
    }
    if not candidates:
        return {**_empty_result(method=method, error="no_face", num_faces=0), "debug": debug}

    strong_primary = [
        c
        for c in candidates
        if _passes_primary_shape(
            c,
            image_width,
            image_height,
            require_strong_fallback_confidence=True,
        )
    ]
    weak_primary_fallback_used = False
    primary_pool = strong_primary
    if not primary_pool:
        primary_pool = [
            c
            for c in candidates
            if _passes_primary_shape(
                c,
                image_width,
                image_height,
                require_strong_fallback_confidence=False,
            )
        ]
        weak_primary_fallback_used = bool(primary_pool)
    if not primary_pool:
        debug["multi_face_decision_reason"] = "all_detections_filtered"
        return {
            **_empty_result(method=method, error="no_valid_face", num_faces=0, confidence=0.0),
            "candidates": candidates,
            "valid_candidates": [],
            "debug": debug,
        }

    scored = sorted(
        (
            {
                **candidate,
                "score": round(_score_face_candidate(candidate, image_width, image_height), 5),
                **{
                    k: round(float(v), 5) if isinstance(v, float) else v
                    for k, v in _face_box_metrics(candidate["bbox"], image_width, image_height).items()
                    if k not in {"bbox"}
                },
            }
            for candidate in primary_pool
        ),
        key=lambda c: (float(c["area"]), float(c["score"])),
        reverse=True,
    )
    primary = scored[0]
    primary_bbox = primary["bbox"]
    primary_area = float(primary["area"])
    primary_method = str(primary.get("method") or method)

    secondary: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate["bbox"] == primary_bbox:
            continue
        metrics = _face_box_metrics(candidate["bbox"], image_width, image_height)
        confidence = float(candidate.get("confidence") or 0.0)
        if confidence < 0.60:
            continue
        if metrics["area"] < primary_area * 0.35:
            continue
        if not (0.65 <= metrics["aspect_ratio"] <= 1.55):
            continue
        if metrics["area_ratio"] < 0.025:
            continue
        if metrics["width"] < image_width * 0.12 and metrics["height"] < image_height * 0.12:
            continue
        if _bbox_iou(candidate["bbox"], primary_bbox) >= 0.30:
            continue
        if _center_inside(candidate["bbox"], primary_bbox):
            continue
        secondary.append({**candidate, **metrics})

    multi_face = len(secondary) > 0
    warnings: list[str] = []
    if raw_count > 1 and not multi_face:
        warnings.append("possible_extra_face_ignored")
    if weak_primary_fallback_used and primary_method.startswith("opencv_haar"):
        warnings.append("weak_haar_primary_used")

    filtered_count = 1 + len(secondary)
    debug.update(
        {
            "filtered_face_count": filtered_count,
            "ignored_face_count": max(0, raw_count - filtered_count),
            "primary_face_bbox": [int(v) for v in primary_bbox],
            "secondary_face_bboxes": [[int(v) for v in c["bbox"]] for c in secondary],
            "multi_face_decision_reason": (
                "strong_separate_secondary_faces"
                if multi_face
                else "single_primary_after_filtering"
            ),
        }
    )
    if warnings:
        debug["warnings"] = warnings

    result = _finalize_bbox(
        primary_bbox,
        confidence=float(primary.get("confidence") or 0.0),
        method=primary_method,
        num_faces=filtered_count,
    )
    result["multi_face"] = multi_face
    result["num_faces"] = filtered_count
    result["candidates"] = candidates
    result["valid_candidates"] = [
        {
            "bbox": [int(v) for v in primary_bbox],
            "confidence": float(primary.get("confidence") or 0.0),
            "method": primary_method,
            "score": primary.get("score"),
            "area_ratio": primary.get("area_ratio"),
            "aspect_ratio": primary.get("aspect_ratio"),
        },
        *[
            {
                "bbox": [int(v) for v in c["bbox"]],
                "confidence": float(c.get("confidence") or 0.0),
                "method": str(c.get("method") or method),
                "area_ratio": round(float(c["area_ratio"]), 5),
                "aspect_ratio": round(float(c["aspect_ratio"]), 3),
            }
            for c in secondary
        ],
    ]
    result["debug"] = debug
    return result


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
        candidates: list[dict[str, Any]] = []
        for d in dets:
            bb = d.location_data.relative_bounding_box
            x1 = max(0, int(bb.xmin * w))
            y1 = max(0, int(bb.ymin * h))
            x2 = min(w, int((bb.xmin + bb.width) * w))
            y2 = min(h, int((bb.ymin + bb.height) * h))
            conf = float(d.score[0]) if d.score is not None else 0.0
            if x2 <= x1 or y2 <= y1:
                continue
            candidates.append({"bbox": [x1, y1, x2, y2], "confidence": conf, "method": "mediapipe_face_detection"})
        if candidates:
            return _resolve_face_candidates(candidates, w, h, method="mediapipe_face_detection")
    return None


def _try_mediapipe_facemesh_bbox(rgb: np.ndarray, w: int, h: int) -> dict[str, Any] | None:
    import mediapipe as mp

    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=2, refine_landmarks=True) as mesh:
        res = mesh.process(rgb)
    if not res.multi_face_landmarks:
        return None
    candidates: list[dict[str, Any]] = []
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
        candidates.append({"bbox": [x1, y1, x2, y2], "confidence": 0.52, "method": "mediapipe_facemesh"})
    if not candidates:
        return None
    # Face mesh does not expose a single confidence; use a conservative proxy.
    return _resolve_face_candidates(candidates, w, h, method="mediapipe_facemesh")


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


def _detect_multiscale_boxes(
    gray: np.ndarray, cascade: cv2.CascadeClassifier, *, min_w: int = 20, min_h: int = 20
) -> np.ndarray | None:
    gh, gw = gray.shape[:2]
    min_side = max(12, min(min_w, gw // 8, gh // 8))
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(int(min_side), int(min_side)),
    )
    if faces is None or len(faces) == 0:
        return None
    return faces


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
        faces_arr = _detect_multiscale_boxes(gray, frontal)
        n_faces = 0 if faces_arr is None else int(len(faces_arr))
        diag["haar_num_faces"] = n_faces

    if (faces_arr is None or n_faces == 0) and profile_xml:
        profile = _load_cascade(profile_xml)
        diag["profile_haar_used"] = True
        if profile is not None:
            faces_arr = _detect_multiscale_boxes(gray, profile)
            n_pf = 0 if faces_arr is None else int(len(faces_arr))
            diag["profile_haar_num_faces"] = n_pf
            if n_pf > 0 and faces_arr is not None:
                n_faces = n_pf

    if faces_arr is None or n_faces == 0:
        return None

    filtered = _filter_haar_face_candidates(
        faces_arr,
        image_width=image_bgr.shape[1],
        image_height=image_bgr.shape[0],
    )
    primary_bbox = filtered["primary_bbox"]
    if primary_bbox is None:
        return {
            **_empty_result(method="opencv_haar_filtered", error="no_valid_face", num_faces=0),
            "debug": {
                "raw_face_count": filtered["raw_face_count"],
                "filtered_face_count": 0,
                "ignored_face_count": filtered["ignored_face_count"],
                "primary_face_bbox": None,
                "secondary_face_bboxes": [],
                "multi_face_decision_reason": "filtered_haar_candidates",
            },
        }

    final_n_faces = int(filtered["filtered_face_count"])
    result = _finalize_bbox(
        primary_bbox,
        confidence=0.46,
        method="opencv_haar_filtered",
        num_faces=final_n_faces,
    )
    result["debug"] = {
        "raw_face_count": filtered["raw_face_count"],
        "filtered_face_count": final_n_faces,
        "ignored_face_count": filtered["ignored_face_count"],
        "primary_face_bbox": [int(v) for v in primary_bbox],
        "secondary_face_bboxes": [
            [int(v) for v in bbox] for bbox in filtered["secondary_bboxes"]
        ],
        "multi_face_decision_reason": "filtered_haar_candidates",
    }
    if filtered["raw_face_count"] > final_n_faces:
        result["debug"]["warnings"] = ["possible_extra_face_ignored"]
    return result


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
