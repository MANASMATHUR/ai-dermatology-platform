from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


class SkinTypeClassifier:
    def __init__(
        self,
        model_path: str = "backend/storage/models/skin_type/skin_type_mobilenet_best.pth",
        class_names_path: str = "backend/storage/models/skin_type/class_names.json",
        device: str = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.class_names = self._load_class_names()
        self.model = self._load_model()
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def _load_class_names(self) -> list[str]:
        if self.class_names_path.exists():
            return json.loads(self.class_names_path.read_text())

        return ["combination", "dry", "normal", "oily"]

    def _build_model(self, num_classes: int) -> nn.Module:
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    def _load_model(self) -> nn.Module:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Skin type model not found: {self.model_path}")

        checkpoint = torch.load(self.model_path, map_location=self.device)

        class_names = checkpoint.get("class_names")
        if class_names:
            self.class_names = class_names

        model = self._build_model(num_classes=len(self.class_names))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)

        return model

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray, skin_mask: np.ndarray | None = None) -> dict[str, Any]:
        if image_bgr is None or not isinstance(image_bgr, np.ndarray):
            raise ValueError("Invalid image input")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # Optional: crop to skin/face region if mask is available
        if skin_mask is not None and np.any(skin_mask > 0):
            ys, xs = np.where(skin_mask > 0)
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())

            pad = 20
            h, w = image_rgb.shape[:2]
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)

            image_rgb = image_rgb[y1:y2, x1:x2]

        pil_image = Image.fromarray(image_rgb)
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)

        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_idx = int(np.argmax(probs))
        top_class = self.class_names[top_idx]
        confidence = float(probs[top_idx])

        all_probs = {
            self.class_names[i]: round(float(probs[i]), 4)
            for i in range(len(self.class_names))
        }

        return {
            "status": "success",
            "skin_type_estimate": top_class,
            "confidence": round(confidence, 4),
            "probabilities": all_probs,
            "label": "AI-estimated skin type visual indicator",
        }

