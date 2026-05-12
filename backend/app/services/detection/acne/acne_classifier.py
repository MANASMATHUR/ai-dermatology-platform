"""
acne_classifier.py
==================

Production-grade acne lesion classifier for AI dermatology platform.

Responsibilities:
- Classify cropped acne lesion images detected by YOLO.
- Supports PyTorch model loading.
- Supports checkpoint/state_dict loading.
- Supports optional timm ConvNeXt/EfficientNet backbones.
- Supports heuristic fallback when model is unavailable.
- Supports single and batch inference.
- JSON-safe output for FastAPI.

Important:
- This file is for software inference support.
- Clinical reliability depends on dataset quality, validation, calibration, and dermatologist review.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

try:
    import timm
except ImportError:  # pragma: no cover
    timm = None


logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


ColorFormat = Literal["bgr", "rgb", "gray", "auto"]
ModelArchitecture = Literal[
    "custom",
    "convnext_tiny",
    "convnext_small",
    "efficientnet_b0",
    "efficientnet_b3",
    "resnet50",
]


ACNE_CLASSES: Tuple[str, ...] = (
    "papule",
    "pustule",
    "whitehead",
    "blackhead",
    "nodule",
    "cystic_acne",
    "non_acne",
)


DEFAULT_MODEL_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_MODEL_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class AcneClassificationResult:
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    severity_hint: str
    used_fallback: bool
    model_version: str
    device: str
    inference_ms: float
    warning: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AcneClassifierError(RuntimeError):
    """Base exception for acne classifier failures."""


class AcneClassifier:
    """
    Acne lesion classifier.

    Parameters
    ----------
    model_path:
        Optional PyTorch checkpoint path.
    architecture:
        Model architecture. Use "custom" for full nn.Module checkpoints.
    image_size:
        Input image size.
    class_names:
        Class order expected from model output.
    device:
        "auto", "cpu", or "cuda".
    allow_fallback:
        If True, uses heuristic fallback if model is missing or unavailable.
    input_color_format:
        Expected input crop format.
    temperature:
        Temperature scaling for confidence calibration.
    confidence_threshold:
        Optional threshold used for warning flag.
    model_version:
        Version label returned in API response.
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        architecture: ModelArchitecture = "custom",
        image_size: int = 224,
        class_names: Sequence[str] = ACNE_CLASSES,
        device: Literal["auto", "cpu", "cuda"] = "auto",
        allow_fallback: bool = True,
        input_color_format: ColorFormat = "bgr",
        temperature: float = 1.0,
        confidence_threshold: float = 0.45,
        model_version: str = "unversioned",
        mean: Sequence[float] = DEFAULT_MODEL_MEAN,
        std: Sequence[float] = DEFAULT_MODEL_STD,
    ) -> None:
        self.class_names: Tuple[str, ...] = tuple(class_names)
        self.num_classes = len(self.class_names)

        self.image_size = int(image_size)
        self.architecture = architecture
        self.allow_fallback = bool(allow_fallback)
        self.input_color_format = input_color_format
        self.temperature = float(temperature)
        self.confidence_threshold = float(confidence_threshold)
        self.model_version = str(model_version)

        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)

        self._validate_config()

        self.device = self._resolve_device(device)
        self.model: Optional[Any] = None

        if model_path:
            self.model = self._load_model(Path(model_path))
        elif self.allow_fallback:
            logger.warning("No classifier model provided. Heuristic fallback enabled.")
        else:
            raise FileNotFoundError(
                "No model_path provided and heuristic fallback is disabled."
            )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def classify(self, lesion_image: np.ndarray) -> Dict[str, Any]:
        start = time.perf_counter()

        try:
            self._validate_image(lesion_image)

            if self.model is not None:
                tensor = self._preprocess_batch([lesion_image])
                result = self._predict_tensor_batch(tensor, start_time=start)[0]
                return result.to_dict()

            if self.allow_fallback:
                return self._classify_with_heuristics(lesion_image, start).to_dict()

            raise AcneClassifierError("Model unavailable and fallback disabled.")

        except Exception as exc:
            logger.exception("Acne classification failed.")
            raise AcneClassifierError(f"Acne classification failed: {exc}") from exc

    def classify_batch(self, lesion_images: Sequence[np.ndarray]) -> List[Dict[str, Any]]:
        start = time.perf_counter()

        if not isinstance(lesion_images, Sequence):
            raise TypeError("lesion_images must be a sequence of NumPy arrays.")

        if len(lesion_images) == 0:
            return []

        for img in lesion_images:
            self._validate_image(img)

        try:
            if self.model is not None:
                tensor = self._preprocess_batch(lesion_images)
                return [
                    result.to_dict()
                    for result in self._predict_tensor_batch(tensor, start_time=start)
                ]

            if self.allow_fallback:
                return [
                    self._classify_with_heuristics(img, time.perf_counter()).to_dict()
                    for img in lesion_images
                ]

            raise AcneClassifierError("Model unavailable and fallback disabled.")

        except Exception as exc:
            logger.exception("Batch acne classification failed.")
            raise AcneClassifierError(f"Batch acne classification failed: {exc}") from exc

    # ------------------------------------------------------------------ #
    # Config validation
    # ------------------------------------------------------------------ #

    def _validate_config(self) -> None:
        missing = set(ACNE_CLASSES) - set(self.class_names)
        if missing:
            raise ValueError(f"class_names missing required classes: {sorted(missing)}")

        if self.image_size <= 0:
            raise ValueError("image_size must be positive.")

        if self.temperature <= 0:
            raise ValueError("temperature must be greater than 0.")

        if self.mean.shape != (3,) or self.std.shape != (3,):
            raise ValueError("mean and std must contain exactly 3 values.")

        if self.input_color_format not in {"bgr", "rgb", "gray", "auto"}:
            raise ValueError("input_color_format must be 'bgr', 'rgb', 'gray', or 'auto'.")

    # ------------------------------------------------------------------ #
    # Device and model loading
    # ------------------------------------------------------------------ #

    def _resolve_device(self, device: str) -> str:
        if torch is None:
            return "cpu"

        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"

        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable. Falling back to CPU.")
            return "cpu"

        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be 'auto', 'cpu', or 'cuda'.")

        return device

    def _load_model(self, model_path: Path) -> Optional[Any]:
        if torch is None:
            if self.allow_fallback:
                logger.warning("PyTorch unavailable. Using heuristic fallback.")
                return None
            raise ImportError("PyTorch is required to load classifier models.")

        if not model_path.exists():
            if self.allow_fallback:
                logger.warning("Model not found at %s. Using fallback.", model_path)
                return None
            raise FileNotFoundError(f"Classifier model not found: {model_path}")

        try:
            checkpoint = torch.load(model_path, map_location=self.device)

            if isinstance(checkpoint, nn.Module):
                model = checkpoint

            elif isinstance(checkpoint, dict):
                self._load_checkpoint_metadata(checkpoint)
                model = self._build_model_from_checkpoint(checkpoint)

            else:
                raise AcneClassifierError(
                    "Unsupported checkpoint format. Expected nn.Module or dict."
                )

            model.to(self.device)
            model.eval()

            logger.info(
                "Loaded acne classifier: path=%s architecture=%s device=%s version=%s",
                model_path,
                self.architecture,
                self.device,
                self.model_version,
            )
            return model

        except Exception as exc:
            if self.allow_fallback:
                logger.exception("Model loading failed. Using heuristic fallback.")
                return None
            raise AcneClassifierError(f"Failed to load classifier model: {exc}") from exc

    def _load_checkpoint_metadata(self, checkpoint: Dict[str, Any]) -> None:
        metadata = checkpoint.get("metadata", {})

        if "class_names" in checkpoint:
            ckpt_classes = tuple(checkpoint["class_names"])
        elif "class_names" in metadata:
            ckpt_classes = tuple(metadata["class_names"])
        else:
            ckpt_classes = None

        if ckpt_classes and ckpt_classes != self.class_names:
            raise AcneClassifierError(
                f"Checkpoint class order mismatch. "
                f"Expected {self.class_names}, got {ckpt_classes}."
            )

        if "image_size" in metadata:
            self.image_size = int(metadata["image_size"])

        if "mean" in metadata:
            self.mean = np.array(metadata["mean"], dtype=np.float32)

        if "std" in metadata:
            self.std = np.array(metadata["std"], dtype=np.float32)

        if "model_version" in metadata:
            self.model_version = str(metadata["model_version"])

        if "architecture" in metadata:
            self.architecture = metadata["architecture"]

    def _build_model_from_checkpoint(self, checkpoint: Dict[str, Any]) -> Any:
        if "model" in checkpoint and isinstance(checkpoint["model"], nn.Module):
            return checkpoint["model"]

        state_dict = (
            checkpoint.get("state_dict")
            or checkpoint.get("model_state_dict")
            or checkpoint.get("weights")
        )

        if state_dict is None:
            raise AcneClassifierError(
                "Checkpoint dict must contain 'model', 'state_dict', "
                "'model_state_dict', or 'weights'."
            )

        model = self._create_architecture()
        model.load_state_dict(state_dict, strict=True)
        return model

    def _create_architecture(self) -> Any:
        if self.architecture == "custom":
            raise AcneClassifierError(
                "Cannot build custom architecture from state_dict automatically. "
                "Use architecture='convnext_tiny', 'efficientnet_b0', etc., "
                "or save full nn.Module."
            )

        if timm is None:
            raise ImportError(
                "timm is required for ConvNeXt/EfficientNet/ResNet model creation. "
                "Install with: pip install timm"
            )

        return timm.create_model(
            self.architecture,
            pretrained=False,
            num_classes=self.num_classes,
        )

    # ------------------------------------------------------------------ #
    # Preprocessing
    # ------------------------------------------------------------------ #

    def _validate_image(self, image: np.ndarray) -> None:
        if not isinstance(image, np.ndarray):
            raise TypeError("lesion_image must be a NumPy array.")

        if image.size == 0:
            raise ValueError("lesion_image is empty.")

        if image.ndim not in (2, 3):
            raise ValueError("lesion_image must have shape HxW or HxWxC.")

        if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
            raise ValueError("lesion_image must have 1, 3, or 4 channels.")

        if not np.issubdtype(image.dtype, np.number):
            raise TypeError("lesion_image must contain numeric pixel values.")

    def _to_rgb(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        if image.shape[2] == 1:
            return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)

        if image.shape[2] == 4:
            if self.input_color_format == "rgb":
                return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)

        if self.input_color_format == "rgb":
            return image.copy()

        if self.input_color_format == "gray":
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        # For backend OpenCV pipelines, BGR is safest default.
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def _preprocess_batch(self, images: Sequence[np.ndarray]) -> Any:
        if torch is None:
            raise AcneClassifierError("PyTorch unavailable.")

        processed: List[np.ndarray] = []

        for image in images:
            rgb = self._to_rgb(image)

            resized = cv2.resize(
                rgb,
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_AREA,
            )

            arr = resized.astype(np.float32)

            if arr.max() > 1.5:
                arr /= 255.0

            arr = (arr - self.mean) / self.std
            arr = np.transpose(arr, (2, 0, 1))
            processed.append(arr)

        batch = np.stack(processed, axis=0).astype(np.float32)
        return torch.from_numpy(batch).to(self.device)

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #

    def _predict_tensor_batch(
        self,
        tensor: Any,
        start_time: float,
    ) -> List[AcneClassificationResult]:
        if torch is None or self.model is None:
            raise AcneClassifierError("Model unavailable.")

        with torch.no_grad():
            logits = self.model(tensor)

            if isinstance(logits, (tuple, list)):
                logits = logits[0]

            if logits.ndim != 2 or logits.shape[1] != self.num_classes:
                raise AcneClassifierError(
                    f"Invalid model output shape {tuple(logits.shape)}. "
                    f"Expected [batch, {self.num_classes}]."
                )

            logits = logits / self.temperature
            probs_batch = torch.softmax(logits, dim=1).detach().cpu().numpy()

        results: List[AcneClassificationResult] = []

        for probs in probs_batch:
            best_idx = int(np.argmax(probs))
            predicted = self.class_names[best_idx]
            confidence = float(probs[best_idx])

            warning = None
            if confidence < self.confidence_threshold:
                warning = "low_confidence_model_prediction"

            probabilities = {
                cls: round(float(prob), 6)
                for cls, prob in zip(self.class_names, probs)
            }

            results.append(
                AcneClassificationResult(
                    predicted_class=predicted,
                    confidence=round(confidence, 6),
                    probabilities=probabilities,
                    severity_hint=self._severity_hint(predicted, confidence),
                    used_fallback=False,
                    model_version=self.model_version,
                    device=self.device,
                    inference_ms=round((time.perf_counter() - start_time) * 1000, 3),
                    warning=warning,
                )
            )

        return results

    # ------------------------------------------------------------------ #
    # Heuristic fallback
    # ------------------------------------------------------------------ #

    def _classify_with_heuristics(
        self,
        image: np.ndarray,
        start_time: float,
    ) -> AcneClassificationResult:
        """
        Conservative fallback classifier.

        This is intentionally low-confidence. It should not be used as a
        medical substitute for a trained, validated classifier.
        """
        rgb = self._to_rgb(image)
        resized = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)

        hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

        h, s, v = cv2.split(hsv)

        red_mask = ((h < 12) | (h > 170)) & (s > 45) & (v > 40)
        white_mask = (s < 45) & (v > 165)
        dark_mask = (v < 65) & (s < 120)

        red_ratio = float(np.mean(red_mask))
        white_ratio = float(np.mean(white_mask))
        dark_ratio = float(np.mean(dark_mask))
        brightness = float(np.mean(v))
        contrast = float(np.std(gray))

        if dark_ratio > 0.08:
            predicted = "blackhead"
            confidence = 0.48
        elif white_ratio > 0.12 and red_ratio < 0.12:
            predicted = "whitehead"
            confidence = 0.46
        elif white_ratio > 0.07 and red_ratio > 0.07:
            predicted = "pustule"
            confidence = 0.47
        elif red_ratio > 0.23 and contrast > 45:
            predicted = "cystic_acne"
            confidence = 0.44
        elif red_ratio > 0.16:
            predicted = "nodule" if brightness < 120 else "papule"
            confidence = 0.45
        else:
            predicted = "non_acne"
            confidence = 0.42

        probabilities = self._make_soft_fallback_distribution(predicted, confidence)

        return AcneClassificationResult(
            predicted_class=predicted,
            confidence=round(confidence, 6),
            probabilities=probabilities,
            severity_hint=self._severity_hint(predicted, confidence),
            used_fallback=True,
            model_version="heuristic_fallback",
            device="cpu",
            inference_ms=round((time.perf_counter() - start_time) * 1000, 3),
            warning="heuristic_fallback_low_trust",
        )

    def _make_soft_fallback_distribution(
        self,
        predicted: str,
        confidence: float,
    ) -> Dict[str, float]:
        remaining = 1.0 - confidence
        others = [cls for cls in self.class_names if cls != predicted]

        probs = {cls: round(remaining / len(others), 6) for cls in others}
        probs[predicted] = round(confidence, 6)

        return {cls: probs[cls] for cls in self.class_names}

    # ------------------------------------------------------------------ #
    # Severity hint
    # ------------------------------------------------------------------ #

    def _severity_hint(self, predicted_class: str, confidence: float) -> str:
        if predicted_class == "non_acne":
            return "none"

        if predicted_class in {"whitehead", "blackhead"}:
            return "mild"

        if predicted_class in {"papule", "pustule"}:
            return "mild_to_moderate" if confidence < 0.75 else "moderate"

        if predicted_class == "nodule":
            return "moderate_to_severe"

        if predicted_class == "cystic_acne":
            return "severe"

        return "unknown"


__all__ = [
    "ACNE_CLASSES",
    "AcneClassifier",
    "AcneClassifierError",
    "AcneClassificationResult",
]
