"""YOLOv8n spot / PIH-like mark detector wrapper."""
from __future__ import annotations

from backend.app.ai.models.detection.yolo_acne_detector import YOLOAcneDetector


class YOLOSpotDetector(YOLOAcneDetector):
    task_key = "spot_detection"
    model_name = "YOLOv8n spot / PIH-like mark detection"
