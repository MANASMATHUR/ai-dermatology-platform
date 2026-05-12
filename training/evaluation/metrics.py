"""metrics.py — Training and evaluation metrics for segmentation and detection."""
from __future__ import annotations
from typing import Any
import numpy as np


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, num_classes: int) -> dict[str, float]:
    ious: list[float] = []
    for cls in range(num_classes):
        intersection = int(np.logical_and(pred_mask == cls, gt_mask == cls).sum())
        union = int(np.logical_or(pred_mask == cls, gt_mask == cls).sum())
        if union == 0:
            continue
        ious.append(intersection / union)
    mean_iou = float(np.mean(ious)) if ious else 0.0
    return {"mean_iou": round(mean_iou, 4), "per_class_iou": [round(v, 4) for v in ious]}


def compute_dice(pred_mask: np.ndarray, gt_mask: np.ndarray, num_classes: int) -> dict[str, float]:
    dices: list[float] = []
    for cls in range(num_classes):
        intersection = int(np.logical_and(pred_mask == cls, gt_mask == cls).sum())
        denom = int((pred_mask == cls).sum()) + int((gt_mask == cls).sum())
        if denom == 0:
            continue
        dices.append(2 * intersection / denom)
    mean_dice = float(np.mean(dices)) if dices else 0.0
    return {"mean_dice": round(mean_dice, 4), "per_class_dice": [round(v, 4) for v in dices]}


def compute_pixel_accuracy(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    return round(int(np.sum(pred_mask == gt_mask)) / max(pred_mask.size, 1), 4)


def compute_precision_recall(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-6)
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def iou_box(box_a: list[float], box_b: list[float]) -> float:
    xa = max(box_a[0], box_b[0]); ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2]); yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return float(inter / max(area_a + area_b - inter, 1e-6))


def format_epoch_summary(epoch: int, train_loss: float, val_metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "train_loss": round(float(train_loss), 4),
        **{k: round(float(v), 4) if isinstance(v, (int, float)) else v for k, v in val_metrics.items()},
    }
