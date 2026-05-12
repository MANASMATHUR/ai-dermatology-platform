"""validation.py — Validation loop for segmentation models."""
from __future__ import annotations
import logging
from typing import Any
from .metrics import compute_iou, compute_dice, compute_pixel_accuracy, format_epoch_summary

logger = logging.getLogger(__name__)


def run_segmentation_validation(
    model,
    val_loader,
    device: str,
    num_classes: int,
    epoch: int,
    train_loss: float,
) -> dict[str, Any]:
    """Run one validation epoch. Returns JSON-safe metrics dict."""
    try:
        import torch
        import numpy as np
    except ImportError as exc:
        raise ImportError("PyTorch is required. pip install torch") from exc

    model.eval()
    all_ious: list[float] = []
    all_dices: list[float] = []
    all_accs: list[float] = []

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            gts = masks.cpu().numpy()
            for pred, gt in zip(preds, gts):
                all_ious.append(compute_iou(pred, gt, num_classes)["mean_iou"])
                all_dices.append(compute_dice(pred, gt, num_classes)["mean_dice"])
                all_accs.append(compute_pixel_accuracy(pred, gt))

    import numpy as np
    val_metrics = {
        "mean_iou": round(float(np.mean(all_ious)) if all_ious else 0.0, 4),
        "mean_dice": round(float(np.mean(all_dices)) if all_dices else 0.0, 4),
        "pixel_accuracy": round(float(np.mean(all_accs)) if all_accs else 0.0, 4),
    }
    return format_epoch_summary(epoch, train_loss, val_metrics)
