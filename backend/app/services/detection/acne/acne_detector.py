"""
acne_detector.py
================
Production-grade acne lesion detector for AI dermatology platform.

Supports:
- YOLOv8 / YOLOv11 through Ultralytics
- CPU / GPU auto device selection
- Single image and batch inference
- JSON-safe FastAPI output
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from ultralytics import YOLO


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)


ACNE_CLASSES: Tuple[str, ...] = (
    "papule",
    "pustule",
    "nodule",
    "whitehead",
    "blackhead",
    "cystic_acne",
)

ImageArray = np.ndarray
BBoxTuple = Tuple[int, int, int, int]


class AcneDetectorError(Exception):
    """Base exception for acne detector errors."""


class ModelFileNotFoundError(AcneDetectorError):
    """Raised when the YOLO model file is missing."""


class InvalidImageError(AcneDetectorError):
    """Raised when an invalid image is provided."""


class InvalidModelClassError(AcneDetectorError):
    """Raised when model classes do not match expected acne classes."""


@dataclass(frozen=True)
class DetectionBox:
    x1: int
    y1: int
    x2: int
    y2: int
    width: int
    height: int


@dataclass(frozen=True)
class DetectionCenter:
    x: int
    y: int


@dataclass(frozen=True)
class AcneDetection:
    bbox: DetectionBox
    class_id: int
    class_name: str
    confidence: float
    center: DetectionCenter
    area: int
    facial_region: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["confidence"] = float(data["confidence"])
        data["area"] = int(data["area"])
        return data


@dataclass(frozen=True)
class AcneDetectionResult:
    image_index: int
    image_shape: Dict[str, int]
    detections: List[Dict[str, Any]]
    count: int
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AcneDetector:
    """
    Acne lesion detector using a trained YOLOv8 / YOLOv11 model.

    The model must be trained with these classes:
    - papule
    - pustule
    - nodule
    - whitehead
    - blackhead
    - cystic_acne
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        image_size: int = 640,
        device: str = "auto",
        class_names: Sequence[str] = ACNE_CLASSES,
        validate_model_classes: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = self._validate_threshold(
            confidence_threshold,
            "confidence_threshold",
        )
        self.iou_threshold = self._validate_threshold(iou_threshold, "iou_threshold")
        self.image_size = self._validate_image_size(image_size)
        self.class_names = tuple(class_names)
        self.device = self._resolve_device(device)

        self._validate_model_path()
        self.model = self._load_model()

        if validate_model_classes:
            self._validate_model_classes()

        logger.info(
            "AcneDetector ready | model=%s | device=%s | conf=%.3f | iou=%.3f | imgsz=%s",
            self.model_path,
            self.device,
            self.confidence_threshold,
            self.iou_threshold,
            self.image_size,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(
        self,
        image: ImageArray,
        facial_regions: Optional[Mapping[str, BBoxTuple]] = None,
    ) -> Dict[str, Any]:
        """
        Detect acne lesions in a single OpenCV / NumPy image.
        """

        result = self.detect_batch(
            images=[image],
            facial_regions_batch=[facial_regions],
        )

        return result[0]

    def detect_batch(
        self,
        images: Sequence[ImageArray],
        facial_regions_batch: Optional[
            Sequence[Optional[Mapping[str, BBoxTuple]]]
        ] = None,
    ) -> List[Dict[str, Any]]:
        """
        Detect acne lesions in multiple images.
        """

        if isinstance(images, np.ndarray):
            raise InvalidImageError(
                "detect_batch() expects a sequence of images. "
                "For a single image, use detect(image)."
            )

        if not isinstance(images, Sequence) or len(images) == 0:
            raise InvalidImageError("images must be a non-empty sequence.")

        validated_images = [
            self._validate_image(image=image, image_index=index)
            for index, image in enumerate(images)
        ]

        if facial_regions_batch is None:
            facial_regions_batch = [None] * len(validated_images)

        if len(facial_regions_batch) != len(validated_images):
            raise ValueError(
                "facial_regions_batch length must match number of images."
            )

        try:
            yolo_results = self.model.predict(
                source=validated_images,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            logger.exception("YOLO acne inference failed.")
            raise AcneDetectorError(f"YOLO acne inference failed: {exc}") from exc

        outputs: List[Dict[str, Any]] = []

        for index, yolo_result in enumerate(yolo_results):
            parsed = self._parse_result(
                result=yolo_result,
                image=validated_images[index],
                image_index=index,
                facial_regions=facial_regions_batch[index],
            )
            outputs.append(parsed.to_dict())

        return outputs

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _validate_model_path(self) -> None:
        if not self.model_path.exists():
            raise ModelFileNotFoundError(
                f"Acne YOLO model file not found: {self.model_path}. "
                "Provide a valid trained YOLOv8/YOLOv11 .pt file."
            )

        if not self.model_path.is_file():
            raise ModelFileNotFoundError(
                f"Acne YOLO model path is not a file: {self.model_path}"
            )

        if self.model_path.suffix.lower() not in {".pt", ".onnx", ".engine"}:
            logger.warning(
                "Model file extension %s is unusual. Expected .pt, .onnx, or .engine.",
                self.model_path.suffix,
            )

    def _load_model(self) -> YOLO:
        try:
            return YOLO(str(self.model_path))
        except Exception as exc:
            logger.exception("Failed to load acne YOLO model.")
            raise AcneDetectorError(
                f"Failed to load YOLO model from {self.model_path}: {exc}"
            ) from exc

    def _validate_model_classes(self) -> None:
        names = getattr(self.model, "names", None)

        if not isinstance(names, dict) or not names:
            logger.warning(
                "Could not validate model class names because model.names is unavailable."
            )
            return

        model_class_names = {str(name) for name in names.values()}
        expected_class_names = set(self.class_names)

        unknown_classes = model_class_names - expected_class_names
        missing_classes = expected_class_names - model_class_names

        if unknown_classes:
            raise InvalidModelClassError(
                "YOLO model contains unsupported classes: "
                f"{sorted(unknown_classes)}. Expected only: {sorted(expected_class_names)}"
            )

        if missing_classes:
            logger.warning(
                "YOLO model is missing some expected acne classes: %s",
                sorted(missing_classes),
            )

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"

        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable. Falling back to CPU.")
            return "cpu"

        return device

    @staticmethod
    def _validate_threshold(value: float, name: str) -> float:
        if not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be numeric.")

        value = float(value)

        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0.0 and 1.0.")

        return value

    @staticmethod
    def _validate_image_size(image_size: int) -> int:
        if not isinstance(image_size, int) or image_size <= 0:
            raise ValueError("image_size must be a positive integer.")

        return image_size

    @staticmethod
    def _validate_image(image: ImageArray, image_index: int) -> ImageArray:
        if image is None:
            raise InvalidImageError(f"Image at index {image_index} is None.")

        if not isinstance(image, np.ndarray):
            raise InvalidImageError(
                f"Image at index {image_index} must be a NumPy array."
            )

        if image.size == 0:
            raise InvalidImageError(f"Image at index {image_index} is empty.")

        if image.ndim not in (2, 3):
            raise InvalidImageError(
                f"Image at index {image_index} must be grayscale or color."
            )

        if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
            raise InvalidImageError(
                f"Image at index {image_index} must have 1, 3, or 4 channels."
            )

        if image.dtype != np.uint8:
            if np.issubdtype(image.dtype, np.floating):
                image = np.clip(image, 0, 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        elif image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

        return np.ascontiguousarray(image)

    # ------------------------------------------------------------------
    # Result parsing
    # ------------------------------------------------------------------

    def _parse_result(
        self,
        result: Any,
        image: ImageArray,
        image_index: int,
        facial_regions: Optional[Mapping[str, BBoxTuple]],
    ) -> AcneDetectionResult:
        height, width = image.shape[:2]
        detections: List[Dict[str, Any]] = []

        boxes = getattr(result, "boxes", None)

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confidences = boxes.conf.detach().cpu().numpy()
            class_ids = boxes.cls.detach().cpu().numpy().astype(int)

            for box, confidence, class_id in zip(xyxy, confidences, class_ids):
                class_name = self._class_name_from_id(class_id, result)

                if class_name not in self.class_names:
                    logger.debug(
                        "Skipping unsupported class from model output: %s",
                        class_name,
                    )
                    continue

                x1, y1, x2, y2 = self._clip_bbox(box, width, height)

                box_width = x2 - x1
                box_height = y2 - y1

                if box_width <= 0 or box_height <= 0:
                    continue

                center_x = int(round(x1 + box_width / 2))
                center_y = int(round(y1 + box_height / 2))
                area = int(box_width * box_height)

                detection = AcneDetection(
                    bbox=DetectionBox(
                        x1=int(x1),
                        y1=int(y1),
                        x2=int(x2),
                        y2=int(y2),
                        width=int(box_width),
                        height=int(box_height),
                    ),
                    class_id=int(class_id),
                    class_name=str(class_name),
                    confidence=round(float(confidence), 6),
                    center=DetectionCenter(
                        x=int(center_x),
                        y=int(center_y),
                    ),
                    area=area,
                    facial_region=self._find_facial_region(
                        center=(center_x, center_y),
                        facial_regions=facial_regions,
                    ),
                )

                detections.append(detection.to_dict())

        return AcneDetectionResult(
            image_index=int(image_index),
            image_shape={
                "height": int(height),
                "width": int(width),
                "channels": int(image.shape[2]) if image.ndim == 3 else 1,
            },
            detections=detections,
            count=int(len(detections)),
            metadata={
                "model_path": str(self.model_path),
                "device": str(self.device),
                "confidence_threshold": float(self.confidence_threshold),
                "iou_threshold": float(self.iou_threshold),
                "image_size": int(self.image_size),
                "classes": list(self.class_names),
            },
        )

    def _class_name_from_id(self, class_id: int, result: Any) -> str:
        names = getattr(result, "names", None)

        if isinstance(names, dict) and class_id in names:
            return str(names[class_id])

        if 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]

        return f"unknown_{class_id}"

    @staticmethod
    def _clip_bbox(
        box: Sequence[float],
        image_width: int,
        image_height: int,
    ) -> BBoxTuple:
        x1, y1, x2, y2 = [float(v) for v in box]

        x1 = int(round(max(0, min(x1, image_width))))
        y1 = int(round(max(0, min(y1, image_height))))
        x2 = int(round(max(0, min(x2, image_width))))
        y2 = int(round(max(0, min(y2, image_height))))

        return x1, y1, x2, y2

    @staticmethod
    def _find_facial_region(
        center: Tuple[int, int],
        facial_regions: Optional[Mapping[str, BBoxTuple]],
    ) -> Optional[str]:
        if not facial_regions:
            return None

        cx, cy = center

        for region_name, region_box in facial_regions.items():
            if region_box is None or len(region_box) != 4:
                continue

            x1, y1, x2, y2 = [int(v) for v in region_box]

            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return str(region_name)

        return None


if __name__ == "__main__":
    detector = AcneDetector(
        model_path="models/acne/acne_yolo.pt",
        confidence_threshold=0.35,
        iou_threshold=0.45,
        image_size=640,
        device="auto",
    )

    image = cv2.imread("sample_face.jpg")

    result = detector.detect(
        image=image,
        facial_regions={
            "forehead": (100, 40, 420, 180),
            "left_cheek": (70, 180, 230, 430),
            "right_cheek": (280, 180, 440, 430),
            "chin": (160, 420, 360, 560),
        },
    )

    print(result)
