"""
face_detection_service.py
=========================
Production-grade face detection service for AI dermatology platform.

Primary detector : RetinaFace
Fallback detector: MediaPipe Face Detection

Version: 1.2.0

Core responsibilities
---------------------
1. Validate uploaded image bytes safely.
2. Decode image into RGB numpy format.
3. Run image quality gates: brightness, blur, contrast, face size.
4. Detect a single clear face using RetinaFace, then MediaPipe fallback.
5. Reject unsafe dermatology inputs: no face, multiple faces, tiny face, blur, poor light, extreme pose.
6. Return face crop, optional aligned face, landmarks, bounding box, quality scores.
7. Provide FastAPI router integration.

Important note
--------------
This service only detects and prepares the face region. It does not diagnose skin disease.
Medical/dermatology analysis should happen in later modules such as skin segmentation,
acne detection, pigmentation mapping, and clinical recommendation services.
"""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from threading import Lock
from typing import Any, Optional, Union

import cv2
import mediapipe as mp
import numpy as np
from retinaface import RetinaFace


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(_handler)


# ---------------------------------------------------------------------------
# Enumerations & Constants
# ---------------------------------------------------------------------------
class DetectorBackend(str, Enum):
    RETINAFACE = "retinaface"
    MEDIAPIPE = "mediapipe"


class RejectionReason(str, Enum):
    INVALID_IMAGE_BYTES = "invalid_image_bytes"
    IMAGE_TOO_LARGE = "image_too_large"
    IMAGE_DIMENSIONS_TOO_LARGE = "image_dimensions_too_large"
    UNSUPPORTED_IMAGE_CHANNELS = "unsupported_image_channels"

    BLURRY = "blurry_image"
    LOW_LIGHT = "low_light"
    OVER_EXPOSED = "over_exposed"
    LOW_CONTRAST = "low_contrast"

    NO_FACE_DETECTED = "no_face_detected"
    MULTIPLE_FACES = "multiple_faces_detected"
    FACE_TOO_SMALL = "face_too_small"
    LOW_CONFIDENCE = "low_confidence"
    EXTREME_POSE = "extreme_pose"
    FACE_NOT_CENTERED = "face_not_centered"
    FACE_OCCLUDED = "face_occluded"

    INTERNAL_ERROR = "internal_error"
    SERVICE_CLOSED = "service_closed"


# Quality thresholds
DEFAULT_BLUR_THRESHOLD: float = 80.0
DEFAULT_BRIGHTNESS_MIN: float = 40.0
DEFAULT_BRIGHTNESS_MAX: float = 235.0
DEFAULT_CONTRAST_MIN: float = 18.0
DEFAULT_MIN_FACE_RATIO: float = 0.08
DEFAULT_MIN_CONFIDENCE: float = 0.70
DEFAULT_TARGET_SIZE: tuple[int, int] = (512, 512)  # width, height
DEFAULT_MAX_INPUT_DIM: int = 1920
DEFAULT_MAX_DECODED_DIM: int = 10000
DEFAULT_MAX_UPLOAD_BYTES: int = 15 * 1024 * 1024  # 15 MB
DEFAULT_STRICT_SINGLE_FACE: bool = True
DEFAULT_FACE_CENTER_MARGIN_RATIO: float = 0.16


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int
    area: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "area", max(0, self.width) * max(0, self.height))

    @property
    def x2(self) -> int:
        return self.x + self.width

    @property
    def y2(self) -> int:
        return self.y + self.height

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0

    def clipped(self, image_width: int, image_height: int) -> "BoundingBox":
        x1 = max(0, min(self.x, image_width - 1))
        y1 = max(0, min(self.y, image_height - 1))
        x2 = max(0, min(self.x2, image_width))
        y2 = max(0, min(self.y2, image_height))
        return BoundingBox(x=x1, y=y1, width=max(0, x2 - x1), height=max(0, y2 - y1))

    def to_dict(self) -> dict[str, int]:
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "area": self.area,
        }


@dataclass
class FaceLandmarks:
    """Five key facial landmarks: eyes, nose, mouth corners."""

    left_eye: Optional[tuple[int, int]] = None
    right_eye: Optional[tuple[int, int]] = None
    nose_tip: Optional[tuple[int, int]] = None
    left_mouth: Optional[tuple[int, int]] = None
    right_mouth: Optional[tuple[int, int]] = None

    def to_dict(self) -> dict[str, Optional[list[int]]]:
        def _fmt(pt: Optional[tuple[int, int]]) -> Optional[list[int]]:
            return [int(pt[0]), int(pt[1])] if pt else None

        return {
            "left_eye": _fmt(self.left_eye),
            "right_eye": _fmt(self.right_eye),
            "nose_tip": _fmt(self.nose_tip),
            "left_mouth": _fmt(self.left_mouth),
            "right_mouth": _fmt(self.right_mouth),
        }


@dataclass
class FaceDetectionResult:
    success: bool
    backend: Optional[str] = None
    confidence: float = 0.0
    bounding_box: Optional[BoundingBox] = None
    landmarks: Optional[FaceLandmarks] = None

    cropped_face: Optional[np.ndarray] = None       # HxWx3 uint8 RGB
    aligned_face: Optional[np.ndarray] = None       # HxWx3 uint8 RGB
    preprocessed_image: Optional[np.ndarray] = None # HxWx3 uint8 RGB

    rejection_reason: Optional[str] = None
    quality_scores: dict[str, float] = field(default_factory=dict)
    processing_time_ms: float = 0.0
    image_shape: Optional[tuple[int, int, int]] = None
    message: Optional[str] = None

    def to_dict(self, include_image: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "success": self.success,
            "backend": self.backend,
            "confidence": round(float(self.confidence), 4),
            "bounding_box": self.bounding_box.to_dict() if self.bounding_box else None,
            "landmarks": self.landmarks.to_dict() if self.landmarks else None,
            "rejection_reason": self.rejection_reason,
            "message": self.message,
            "quality_scores": {k: round(float(v), 4) for k, v in self.quality_scores.items()},
            "processing_time_ms": round(float(self.processing_time_ms), 2),
            "image_shape": list(self.image_shape) if self.image_shape else None,
        }

        if include_image:
            for attr, label in (
                ("cropped_face", "cropped_face_b64"),
                ("aligned_face", "aligned_face_b64"),
                ("preprocessed_image", "preprocessed_image_b64"),
            ):
                arr = getattr(self, attr)
                if arr is not None:
                    result[label] = self._encode_rgb_image(arr)

        return result

    @staticmethod
    def _encode_rgb_image(image: np.ndarray, quality: int = 90) -> str:
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), encode_params)
        if not ok:
            raise ValueError("Failed to encode image as JPEG.")
        return base64.b64encode(buf).decode("utf-8")


# ---------------------------------------------------------------------------
# Helper: preprocessing utilities
# ---------------------------------------------------------------------------
class _ImagePreprocessor:
    """Static utility methods for image preprocessing."""

    @staticmethod
    def ensure_rgb(image: np.ndarray) -> np.ndarray:
        """
        Ensure image is RGB uint8.

        Expected normal path:
        - detect_from_bytes() decodes BGR and converts BGR -> RGB.
        - detect_face() receives RGB image.

        This function handles grayscale/BGRA safely but does not blindly swap BGR/RGB
        for 3-channel arrays because there is no reliable way to know the source order.
        """
        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("image must be a numpy ndarray")

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        elif image.ndim == 3 and image.shape[2] == 3:
            image = image
        else:
            raise ValueError(f"Unsupported image shape/channels: {image.shape}")

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        return image

    @staticmethod
    def downscale_if_needed(image: np.ndarray, max_dim: int) -> tuple[np.ndarray, float]:
        """
        Downscale very large input for faster inference.

        Returns
        -------
        processed_image, scale
        where scale means processed_dim / original_dim.
        """
        h, w = image.shape[:2]
        largest = max(h, w)
        if largest <= max_dim:
            return image, 1.0

        scale = max_dim / float(largest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale

    @staticmethod
    def brightness_correction(image: np.ndarray) -> np.ndarray:
        """
        CLAHE enhancement on LAB L-channel.
        Helps detection, but downstream medical color analysis should use calibrated/original images.
        """
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_ch)
        enhanced_lab = cv2.merge([l_enhanced, a_ch, b_ch])
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

    @staticmethod
    def normalize(image: np.ndarray) -> np.ndarray:
        """Per-channel min-max normalization to [0, 255] uint8."""
        out = np.zeros_like(image, dtype=np.float32)
        for c in range(image.shape[2]):
            ch = image[:, :, c].astype(np.float32)
            mn, mx = float(ch.min()), float(ch.max())
            if mx > mn:
                out[:, :, c] = (ch - mn) / (mx - mn) * 255.0
            else:
                out[:, :, c] = ch
        return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Main Service
# ---------------------------------------------------------------------------
class FaceDetectionService:
    """
    Production-grade face detection service optimized for dermatology imaging.

    Parameters
    ----------
    blur_threshold:
        Laplacian variance below this is rejected as blurry.
    brightness_min / brightness_max:
        Mean pixel brightness bounds.
    contrast_min:
        Minimum grayscale standard deviation.
    min_face_ratio:
        Minimum face area divided by image area.
    min_confidence:
        Minimum detector confidence.
    target_size:
        Output crop/alignment size as (width, height).
    max_input_dim:
        Largest dimension after downscale before inference.
    max_upload_bytes:
        Maximum upload byte size accepted by detect_from_bytes().
    max_decoded_dim:
        Maximum decoded width or height allowed.
    strict_single_face:
        Reject multiple faces. Recommended True for dermatology.
    apply_brightness_correction:
        Apply CLAHE before detection.
    apply_normalize:
        Apply per-channel normalization before detection.
    require_centered_face:
        Reject faces too close to edges. Recommended True for consistent capture.
    """

    def __init__(
        self,
        blur_threshold: float = DEFAULT_BLUR_THRESHOLD,
        brightness_min: float = DEFAULT_BRIGHTNESS_MIN,
        brightness_max: float = DEFAULT_BRIGHTNESS_MAX,
        contrast_min: float = DEFAULT_CONTRAST_MIN,
        min_face_ratio: float = DEFAULT_MIN_FACE_RATIO,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
        max_input_dim: int = DEFAULT_MAX_INPUT_DIM,
        max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
        max_decoded_dim: int = DEFAULT_MAX_DECODED_DIM,
        strict_single_face: bool = DEFAULT_STRICT_SINGLE_FACE,
        apply_brightness_correction: bool = True,
        apply_normalize: bool = False,
        require_centered_face: bool = True,
        face_center_margin_ratio: float = DEFAULT_FACE_CENTER_MARGIN_RATIO,
        warmup: bool = False,
    ) -> None:
        self.blur_threshold = blur_threshold
        self.brightness_min = brightness_min
        self.brightness_max = brightness_max
        self.contrast_min = contrast_min
        self.min_face_ratio = min_face_ratio
        self.min_confidence = min_confidence
        self.target_size = target_size
        self.max_input_dim = max_input_dim
        self.max_upload_bytes = max_upload_bytes
        self.max_decoded_dim = max_decoded_dim
        self.strict_single_face = strict_single_face
        self.apply_brightness_correction = apply_brightness_correction
        self.apply_normalize = apply_normalize
        self.require_centered_face = require_centered_face
        self.face_center_margin_ratio = face_center_margin_ratio

        self._preprocessor = _ImagePreprocessor()
        self._closed = False

        # MediaPipe can be unsafe under concurrent access in some server setups.
        self._mp_lock = Lock()
        self._retina_lock = Lock()

        self._mp_face_detection = mp.solutions.face_detection
        self._mp_detector = self._mp_face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=self.min_confidence,
        )

        logger.info(
            "FaceDetectionService initialized | blur=%.1f | brightness=[%.0f, %.0f] | "
            "contrast_min=%.1f | min_face_ratio=%.2f | min_conf=%.2f | target=%s | strict_single_face=%s",
            self.blur_threshold,
            self.brightness_min,
            self.brightness_max,
            self.contrast_min,
            self.min_face_ratio,
            self.min_confidence,
            self.target_size,
            self.strict_single_face,
        )

        if warmup:
            self.warmup_models()

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------
    def __enter__(self) -> "FaceDetectionService":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release native MediaPipe resources. Safe to call multiple times."""
        if self._closed:
            return
        try:
            with self._mp_lock:
                self._mp_detector.close()
        except Exception as exc:
            logger.warning("Error closing MediaPipe detector: %s", exc)
        finally:
            self._closed = True
            logger.info("FaceDetectionService closed.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect_face(
        self,
        image: np.ndarray,
        *,
        include_preprocessed: bool = False,
        run_alignment: bool = True,
    ) -> FaceDetectionResult:
        """Detect and validate one face from an RGB image."""
        t0 = time.perf_counter()

        try:
            self._assert_open()
            image = self._preprocessor.ensure_rgb(image)
            original_shape = image.shape

            quality = self._compute_quality_scores(image)

            # Quality gates before enhancement.
            gate_result = self._run_global_quality_gates(quality, t0)
            if gate_result is not None:
                return gate_result

            proc, scale = self._preprocessor.downscale_if_needed(image, self.max_input_dim)
            quality["downscale_factor"] = scale

            if self.apply_brightness_correction:
                proc = self._preprocessor.brightness_correction(proc)
            if self.apply_normalize:
                proc = self._preprocessor.normalize(proc)

            detection = self._detect_retinaface(proc)

            if detection is None:
                logger.info("RetinaFace found no valid face; falling back to MediaPipe.")
                detection = self._detect_mediapipe(proc)

            if detection is None:
                return self._reject(
                    RejectionReason.NO_FACE_DETECTED,
                    quality_scores=quality,
                    elapsed_ms=self._elapsed(t0),
                    message="No valid face was detected.",
                )

            backend, bbox, landmarks, confidence, face_count = detection

            if self.strict_single_face and face_count > 1:
                quality["face_count"] = float(face_count)
                return self._reject(
                    RejectionReason.MULTIPLE_FACES,
                    quality_scores=quality,
                    elapsed_ms=self._elapsed(t0),
                    message="Multiple faces were detected. Upload one clear face only.",
                )

            if confidence < self.min_confidence:
                return self._reject(
                    RejectionReason.LOW_CONFIDENCE,
                    quality_scores=quality,
                    elapsed_ms=self._elapsed(t0),
                    message="Face detector confidence is too low.",
                )

            img_h, img_w = proc.shape[:2]
            bbox = bbox.clipped(img_w, img_h)
            face_ratio = bbox.area / float(img_h * img_w)
            quality["face_ratio"] = face_ratio
            quality["face_count"] = float(face_count)

            if face_ratio < self.min_face_ratio:
                return self._reject(
                    RejectionReason.FACE_TOO_SMALL,
                    quality_scores=quality,
                    elapsed_ms=self._elapsed(t0),
                    message="Face is too small in the image.",
                )

            if self.require_centered_face and not self._is_face_centered(bbox, proc.shape):
                return self._reject(
                    RejectionReason.FACE_NOT_CENTERED,
                    quality_scores=quality,
                    elapsed_ms=self._elapsed(t0),
                    message="Face is not centered enough for reliable dermatology analysis.",
                )

            quality_ok, q_reason, q_message = self.validate_face_quality(proc, bbox, landmarks)
            if not quality_ok:
                return self._reject(
                    q_reason or RejectionReason.INTERNAL_ERROR,
                    quality_scores=quality,
                    elapsed_ms=self._elapsed(t0),
                    message=q_message,
                )

            cropped = self.crop_face(proc, bbox)
            aligned = self.align_face(proc, landmarks) if run_alignment else None

            elapsed = self._elapsed(t0)
            logger.info(
                "Face detected | backend=%s | conf=%.3f | ratio=%.3f | original_shape=%s | processed_shape=%s | %.1f ms",
                backend,
                confidence,
                face_ratio,
                original_shape,
                proc.shape,
                elapsed,
            )

            return FaceDetectionResult(
                success=True,
                backend=str(backend),
                confidence=confidence,
                bounding_box=bbox,
                landmarks=landmarks,
                cropped_face=cropped,
                aligned_face=aligned,
                preprocessed_image=proc if include_preprocessed else None,
                quality_scores=quality,
                processing_time_ms=elapsed,
                image_shape=proc.shape,
                message="Face detected successfully.",
            )

        except RuntimeError as exc:
            logger.exception("Runtime error in detect_face: %s", exc)
            return FaceDetectionResult(
                success=False,
                rejection_reason=RejectionReason.SERVICE_CLOSED.value
                if "closed" in str(exc).lower()
                else RejectionReason.INTERNAL_ERROR.value,
                message=str(exc),
                processing_time_ms=self._elapsed(t0),
            )
        except ValueError as exc:
            logger.exception("Invalid image in detect_face: %s", exc)
            return FaceDetectionResult(
                success=False,
                rejection_reason=RejectionReason.UNSUPPORTED_IMAGE_CHANNELS.value,
                message=str(exc),
                processing_time_ms=self._elapsed(t0),
            )
        except Exception as exc:
            logger.exception("Unexpected error in detect_face: %s", exc)
            return FaceDetectionResult(
                success=False,
                rejection_reason=RejectionReason.INTERNAL_ERROR.value,
                message=str(exc),
                processing_time_ms=self._elapsed(t0),
            )

    def detect_from_bytes(
        self,
        image_bytes: bytes,
        *,
        include_preprocessed: bool = False,
        run_alignment: bool = True,
    ) -> FaceDetectionResult:
        """
        Decode raw image bytes and run detect_face().
        Suitable for FastAPI UploadFile content.
        """
        t0 = time.perf_counter()

        if not image_bytes:
            return self._reject(
                RejectionReason.INVALID_IMAGE_BYTES,
                elapsed_ms=self._elapsed(t0),
                message="Empty image upload.",
            )

        if len(image_bytes) > self.max_upload_bytes:
            return self._reject(
                RejectionReason.IMAGE_TOO_LARGE,
                elapsed_ms=self._elapsed(t0),
                message=f"Image is larger than {self.max_upload_bytes} bytes.",
            )

        try:
            buf = np.frombuffer(image_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)

            if bgr is None:
                logger.error("cv2.imdecode returned None; invalid/corrupt image bytes.")
                return self._reject(
                    RejectionReason.INVALID_IMAGE_BYTES,
                    elapsed_ms=self._elapsed(t0),
                    message="Invalid or corrupt image bytes.",
                )

            if max(bgr.shape[:2]) > self.max_decoded_dim:
                return self._reject(
                    RejectionReason.IMAGE_DIMENSIONS_TOO_LARGE,
                    elapsed_ms=self._elapsed(t0),
                    message=f"Decoded image dimension exceeds {self.max_decoded_dim}px.",
                )

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return self.detect_face(
                rgb,
                include_preprocessed=include_preprocessed,
                run_alignment=run_alignment,
            )

        except Exception as exc:
            logger.exception("Unexpected error in detect_from_bytes: %s", exc)
            return FaceDetectionResult(
                success=False,
                rejection_reason=RejectionReason.INTERNAL_ERROR.value,
                message=str(exc),
                processing_time_ms=self._elapsed(t0),
            )

    def process_batch(
        self,
        images: list[np.ndarray],
        *,
        run_alignment: bool = True,
        include_preprocessed: bool = False,
        fail_fast: bool = False,
    ) -> list[FaceDetectionResult]:
        """Process a list of RGB images and return one result per image."""
        results: list[FaceDetectionResult] = []
        t_batch = time.perf_counter()

        for idx, img in enumerate(images):
            res = self.detect_face(
                img,
                run_alignment=run_alignment,
                include_preprocessed=include_preprocessed,
            )
            results.append(res)

            if fail_fast and res.rejection_reason == RejectionReason.INTERNAL_ERROR.value:
                logger.error("Batch stopped at item %d due to internal error.", idx)
                break

        total_ms = self._elapsed(t_batch)
        success_count = sum(1 for r in results if r.success)
        logger.info(
            "Batch complete | %d/%d succeeded | total=%.1f ms | avg=%.1f ms/image",
            success_count,
            len(results),
            total_ms,
            total_ms / len(results) if results else 0.0,
        )
        return results

    def crop_face(
        self,
        image: np.ndarray,
        bbox: BoundingBox,
        *,
        padding_ratio: float = 0.28,
        forehead_extra_ratio: float = 0.18,
        target_size: Optional[tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Dermatology-safe crop.
        Keeps more forehead, cheeks, and jaw context than a tight face crop.
        """
        h_img, w_img = image.shape[:2]
        out_w, out_h = target_size or self.target_size

        pad_x = int(round(bbox.width * padding_ratio))
        pad_y = int(round(bbox.height * padding_ratio))
        forehead_extra = int(round(bbox.height * forehead_extra_ratio))

        x1 = max(0, bbox.x - pad_x)
        y1 = max(0, bbox.y - pad_y - forehead_extra)
        x2 = min(w_img, bbox.x2 + pad_x)
        y2 = min(h_img, bbox.y2 + pad_y)

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            logger.warning("Empty crop region; returning blank patch.")
            return np.zeros((out_h, out_w, 3), dtype=np.uint8)

        return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)

    def align_face(
        self,
        image: np.ndarray,
        landmarks: Optional[FaceLandmarks],
        *,
        target_size: Optional[tuple[int, int]] = None,
    ) -> Optional[np.ndarray]:
        """
        Align face using eye landmarks.

        Returns a normalized face canvas, not merely a rotated full image.
        If eye landmarks are missing, returns None.
        """
        if landmarks is None or landmarks.left_eye is None or landmarks.right_eye is None:
            logger.debug("align_face: missing eye landmarks; skipping.")
            return None

        out_w, out_h = target_size or self.target_size

        le = np.array(landmarks.left_eye, dtype=np.float32)
        re = np.array(landmarks.right_eye, dtype=np.float32)
        eye_vec = re - le
        eye_dist_src = float(np.linalg.norm(eye_vec))

        if eye_dist_src < 1.0:
            logger.debug("align_face: degenerate eye distance; skipping.")
            return None

        desired_left = np.array([out_w * 0.30, out_h * 0.36], dtype=np.float32)
        desired_right = np.array([out_w * 0.70, out_h * 0.36], dtype=np.float32)
        desired_center = (desired_left + desired_right) / 2.0
        desired_eye_dist = float(np.linalg.norm(desired_right - desired_left))

        angle = float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0])))
        scale = desired_eye_dist / eye_dist_src
        eye_center = (le + re) / 2.0

        M = cv2.getRotationMatrix2D(tuple(eye_center), angle, scale)

        # Translate rotated/scaled eye center into desired output eye center.
        projected_center_x = M[0, 0] * eye_center[0] + M[0, 1] * eye_center[1] + M[0, 2]
        projected_center_y = M[1, 0] * eye_center[0] + M[1, 1] * eye_center[1] + M[1, 2]
        M[0, 2] += desired_center[0] - projected_center_x
        M[1, 2] += desired_center[1] - projected_center_y

        aligned = cv2.warpAffine(
            image,
            M,
            (out_w, out_h),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        logger.debug("align_face: angle=%.2f | scale=%.3f", angle, scale)
        return aligned

    def validate_face_quality(
        self,
        image: np.ndarray,
        bbox: BoundingBox,
        landmarks: Optional[FaceLandmarks],
    ) -> tuple[bool, Optional[RejectionReason], Optional[str]]:
        """Run dermatology-specific checks on detected face region."""
        if landmarks and landmarks.left_eye and landmarks.right_eye:
            le = np.array(landmarks.left_eye, dtype=float)
            re = np.array(landmarks.right_eye, dtype=float)
            eye_dx = abs(re[0] - le[0])
            eye_dy = abs(re[1] - le[1])

            if eye_dx < 5:
                return False, RejectionReason.EXTREME_POSE, "Eye geometry is invalid."

            # This detects strong roll/tilt. True yaw needs FaceMesh/PnP later.
            if (eye_dy / eye_dx) > 0.35:
                return False, RejectionReason.EXTREME_POSE, "Face tilt is too extreme."

        h, w = image.shape[:2]
        clipped = bbox.clipped(w, h)
        face_patch = image[clipped.y : clipped.y2, clipped.x : clipped.x2]

        if face_patch.size == 0:
            return False, RejectionReason.NO_FACE_DETECTED, "Detected face crop is empty."

        face_blur = self._laplacian_variance(face_patch)
        if face_blur < self.blur_threshold * 0.80:
            return False, RejectionReason.BLURRY, "Face region is too blurry."

        if self._detect_basic_occlusion(face_patch):
            return False, RejectionReason.FACE_OCCLUDED, "Face appears heavily occluded."

        return True, None, None

    def warmup_models(self) -> None:
        """Optional warmup to reduce first-request latency."""
        dummy = np.full((256, 256, 3), 128, dtype=np.uint8)
        try:
            self._detect_retinaface(dummy)
        except Exception as exc:
            logger.debug("RetinaFace warmup ignored: %s", exc)
        try:
            self._detect_mediapipe(dummy)
        except Exception as exc:
            logger.debug("MediaPipe warmup ignored: %s", exc)
        logger.info("Face detection models warmed up.")

    # ------------------------------------------------------------------
    # Internal detectors
    # ------------------------------------------------------------------
    def _detect_retinaface(
        self,
        image: np.ndarray,
    ) -> Optional[tuple[str, BoundingBox, FaceLandmarks, float, int]]:
        try:
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # Lock helps avoid backend instability under concurrent requests.
            with self._retina_lock:
                detections = RetinaFace.detect_faces(bgr, threshold=self.min_confidence)

            if not detections or not isinstance(detections, dict):
                logger.debug("RetinaFace returned no detections.")
                return None

            valid_items: list[tuple[str, dict[str, Any], int]] = []
            for key, det in detections.items():
                fa = det.get("facial_area", [])
                if len(fa) < 4:
                    continue
                x1, y1, x2, y2 = [int(v) for v in fa[:4]]
                area = max(0, x2 - x1) * max(0, y2 - y1)
                if area > 0:
                    valid_items.append((key, det, area))

            face_count = len(valid_items)
            if face_count == 0:
                return None

            _, best_det, _ = max(valid_items, key=lambda item: item[2])
            fa = best_det["facial_area"]
            x1, y1, x2, y2 = [int(v) for v in fa[:4]]
            score = float(best_det.get("score", 1.0))
            lm_raw = best_det.get("landmarks", {})

            bbox = BoundingBox(x=x1, y=y1, width=x2 - x1, height=y2 - y1)

            def _lm(key: str) -> Optional[tuple[int, int]]:
                pt = lm_raw.get(key)
                if pt is None:
                    return None
                return int(round(pt[0])), int(round(pt[1]))

            landmarks = FaceLandmarks(
                left_eye=_lm("left_eye"),
                right_eye=_lm("right_eye"),
                nose_tip=_lm("nose"),
                left_mouth=_lm("left_mouth"),
                right_mouth=_lm("right_mouth"),
            )

            logger.debug("RetinaFace detected %d face(s); best bbox=%s score=%.3f", face_count, fa, score)
            return DetectorBackend.RETINAFACE.value, bbox, landmarks, score, face_count

        except Exception as exc:
            logger.warning("RetinaFace detector raised an exception: %s", exc)
            return None

    def _detect_mediapipe(
        self,
        image: np.ndarray,
    ) -> Optional[tuple[str, BoundingBox, FaceLandmarks, float, int]]:
        try:
            h, w = image.shape[:2]

            with self._mp_lock:
                mp_result = self._mp_detector.process(image)

            if not mp_result.detections:
                logger.debug("MediaPipe returned no detections.")
                return None

            detections = list(mp_result.detections)
            face_count = len(detections)

            best_det = max(
                detections,
                key=lambda d: (
                    d.location_data.relative_bounding_box.width
                    * d.location_data.relative_bounding_box.height
                ),
            )

            rbb = best_det.location_data.relative_bounding_box
            x1 = max(0, int(round(rbb.xmin * w)))
            y1 = max(0, int(round(rbb.ymin * h)))
            bw = int(round(rbb.width * w))
            bh = int(round(rbb.height * h))
            bbox = BoundingBox(x=x1, y=y1, width=bw, height=bh).clipped(w, h)

            score = float(best_det.score[0] if best_det.score else self.min_confidence)

            def _mp_lm(idx: int) -> Optional[tuple[int, int]]:
                kps = best_det.location_data.relative_keypoints
                if idx >= len(kps):
                    return None
                return int(round(kps[idx].x * w)), int(round(kps[idx].y * h))

            right_eye = _mp_lm(0)
            left_eye = _mp_lm(1)
            nose_tip = _mp_lm(2)
            mouth_center = _mp_lm(3)

            landmarks = FaceLandmarks(
                right_eye=right_eye,
                left_eye=left_eye,
                nose_tip=nose_tip,
                left_mouth=self._approx_mouth_corner(left_eye, right_eye, mouth_center, side="left"),
                right_mouth=self._approx_mouth_corner(left_eye, right_eye, mouth_center, side="right"),
            )

            logger.debug(
                "MediaPipe detected %d face(s); best bbox=(%d,%d,%d,%d) score=%.3f",
                face_count,
                bbox.x,
                bbox.y,
                bbox.width,
                bbox.height,
                score,
            )
            return DetectorBackend.MEDIAPIPE.value, bbox, landmarks, score, face_count

        except Exception as exc:
            logger.warning("MediaPipe detector raised an exception: %s", exc)
            return None

    @staticmethod
    def _approx_mouth_corner(
        left_eye: Optional[tuple[int, int]],
        right_eye: Optional[tuple[int, int]],
        mouth_center: Optional[tuple[int, int]],
        *,
        side: str,
        half_width_ratio: float = 0.20,
    ) -> Optional[tuple[int, int]]:
        """Approximate mouth corners when MediaPipe provides only mouth center."""
        if mouth_center is None:
            return None
        if left_eye is None or right_eye is None:
            return mouth_center

        eye_vec = np.array(right_eye, dtype=float) - np.array(left_eye, dtype=float)
        eye_len = float(np.linalg.norm(eye_vec))
        if eye_len < 1.0:
            return mouth_center

        unit_eye = eye_vec / eye_len
        offset = unit_eye * (eye_len * half_width_ratio)
        mc = np.array(mouth_center, dtype=float)
        pt = mc + offset if side == "right" else mc - offset
        return int(round(pt[0])), int(round(pt[1]))

    # ------------------------------------------------------------------
    # Internal quality helpers
    # ------------------------------------------------------------------
    def _run_global_quality_gates(
        self,
        quality: dict[str, float],
        t0: float,
    ) -> Optional[FaceDetectionResult]:
        if quality["brightness"] < self.brightness_min:
            return self._reject(
                RejectionReason.LOW_LIGHT,
                quality_scores=quality,
                elapsed_ms=self._elapsed(t0),
                message="Image is too dark.",
            )

        if quality["brightness"] > self.brightness_max:
            return self._reject(
                RejectionReason.OVER_EXPOSED,
                quality_scores=quality,
                elapsed_ms=self._elapsed(t0),
                message="Image is over-exposed.",
            )

        if quality["blur"] < self.blur_threshold:
            return self._reject(
                RejectionReason.BLURRY,
                quality_scores=quality,
                elapsed_ms=self._elapsed(t0),
                message="Image is too blurry.",
            )

        if quality["contrast"] < self.contrast_min:
            return self._reject(
                RejectionReason.LOW_CONTRAST,
                quality_scores=quality,
                elapsed_ms=self._elapsed(t0),
                message="Image contrast is too low.",
            )

        return None

    @staticmethod
    def _laplacian_variance(image: np.ndarray) -> float:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _compute_quality_scores(self, image: np.ndarray) -> dict[str, float]:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return {
            "brightness": float(gray.mean()),
            "blur": self._laplacian_variance(image),
            "contrast": float(gray.std()),
        }

    def _is_face_centered(self, bbox: BoundingBox, image_shape: tuple[int, int, int]) -> bool:
        h, w = image_shape[:2]
        cx, cy = bbox.center
        margin_x = w * self.face_center_margin_ratio
        margin_y = h * self.face_center_margin_ratio
        return margin_x <= cx <= (w - margin_x) and margin_y <= cy <= (h - margin_y)

    @staticmethod
    def _detect_basic_occlusion(face_patch: np.ndarray) -> bool:
        """
        Lightweight occlusion heuristic.

        Flags extreme dark coverage that often means sunglasses, masks, shadows,
        or camera obstruction. This is intentionally conservative.
        """
        if face_patch.size == 0:
            return True

        gray = cv2.cvtColor(face_patch, cv2.COLOR_RGB2GRAY)
        dark_ratio = float(np.mean(gray < 25))
        bright_ratio = float(np.mean(gray > 245))

        # Conservative thresholds. Avoid rejecting normal skin/hair too often.
        return dark_ratio > 0.45 or bright_ratio > 0.55

    def _assert_open(self) -> None:
        if self._closed:
            raise RuntimeError("FaceDetectionService has been closed. Create a new instance.")

    @staticmethod
    def _elapsed(t0: float) -> float:
        return (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def _reject(
        reason: Union[RejectionReason, str],
        *,
        quality_scores: Optional[dict[str, float]] = None,
        elapsed_ms: float = 0.0,
        message: Optional[str] = None,
    ) -> FaceDetectionResult:
        reason_value = reason.value if isinstance(reason, RejectionReason) else str(reason)
        logger.info("Face rejected: %s | quality=%s | message=%s", reason_value, quality_scores, message)
        return FaceDetectionResult(
            success=False,
            rejection_reason=reason_value,
            quality_scores=quality_scores or {},
            processing_time_ms=elapsed_ms,
            message=message,
        )


# ---------------------------------------------------------------------------
# FastAPI router
# ---------------------------------------------------------------------------
try:
    from fastapi import APIRouter, File, HTTPException, Query, UploadFile
    from fastapi.responses import JSONResponse

    router = APIRouter(prefix="/v1/face", tags=["face-detection"])
    _service = FaceDetectionService(warmup=False)

    @router.post(
        "/detect",
        summary="Detect and validate a single face in an uploaded image.",
        response_description="FaceDetectionResult as JSON.",
    )
    async def detect(
        file: UploadFile = File(..., description="JPEG / PNG / WebP image."),
        include_image: bool = Query(False, description="Base64-encode crops in response."),
        run_alignment: bool = Query(True, description="Return eye-aligned face canvas when possible."),
        include_preprocessed: bool = Query(False, description="Include full preprocessed frame as base64 if include_image=true."),
    ) -> JSONResponse:
        """Upload an image and receive detection metadata, quality scores, and optional crops."""
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

        raw = await file.read()
        result = _service.detect_from_bytes(
            raw,
            run_alignment=run_alignment,
            include_preprocessed=include_preprocessed,
        )
        payload = result.to_dict(include_image=include_image)

        if not result.success:
            raise HTTPException(status_code=422, detail=payload)

        return JSONResponse(status_code=200, content=payload)

    @router.get(
        "/health",
        summary="Liveness check for face detection service.",
    )
    async def health() -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "service": "FaceDetectionService",
                "version": "1.2.0",
                "min_confidence": _service.min_confidence,
                "min_face_ratio": _service.min_face_ratio,
                "strict_single_face": _service.strict_single_face,
            },
        )

except ImportError:
    # FastAPI is optional. The service can still be imported and used directly.
    router = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------
def _build_synthetic_image(height: int = 640, width: int = 480) -> np.ndarray:
    synthetic = np.zeros((height, width, 3), dtype=np.uint8)
    for row in range(height):
        synthetic[row, :] = int(row / height * 160) + 60
    return synthetic


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    print("=" * 72)
    print("FaceDetectionService smoke test")
    print("=" * 72)

    synthetic = _build_synthetic_image()

    print("\n[1] Instantiate service")
    svc = FaceDetectionService(blur_threshold=20.0, warmup=False)
    print("OK")

    print("\n[2] Compute quality scores")
    scores = svc._compute_quality_scores(synthetic)
    print(scores)

    print("\n[3] Detect face on synthetic non-face image")
    result = svc.detect_face(synthetic)
    print(result.to_dict(include_image=False))

    print("\n[4] Alignment with synthetic landmarks")
    lm = FaceLandmarks(
        left_eye=(130, 210),
        right_eye=(350, 220),
        nose_tip=(240, 310),
        left_mouth=(175, 405),
        right_mouth=(315, 410),
    )
    aligned = svc.align_face(synthetic, lm, target_size=(256, 256))
    assert aligned is not None and aligned.shape == (256, 256, 3)
    print(f"aligned shape={aligned.shape}")

    print("\n[5] Batch test")
    batch_results = svc.process_batch([synthetic.copy(), synthetic.copy()])
    assert len(batch_results) == 2
    print([r.rejection_reason for r in batch_results])

    print("\n[6] Context manager close guard")
    with FaceDetectionService(warmup=False) as tmp:
        _ = tmp.detect_face(synthetic)
    try:
        _ = tmp.detect_face(synthetic)
        print("ERROR: expected RuntimeError after close")
        sys.exit(1)
    except Exception:
        print("close guard OK")

    svc.close()

    print("\n" + "=" * 72)
    print("Smoke tests completed.")
    print("=" * 72)
