"""segmentation_trainer.py — UNet/DeepLabV3 segmentation trainer."""
from __future__ import annotations
import logging
import random
from pathlib import Path
from typing import Any
import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Training config not found: {config_path}")
    with open(path) as f:
        return yaml.safe_load(f)


def train_segmentation_model(config_path: str) -> dict[str, Any]:
    """
    Train a segmentation model from a config YAML.
    Raises FileNotFoundError if dataset paths are missing.
    Raises ImportError if required packages are not installed.
    """
    config = load_config(config_path)

    try:
        import torch
        import torch.nn as nn
        from torch.optim import AdamW
        from torch.optim.lr_scheduler import CosineAnnealingLR
    except ImportError as exc:
        raise ImportError("PyTorch is required. pip install torch") from exc

    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "segmentation_models_pytorch is required. "
            "pip install segmentation-models-pytorch"
        ) from exc

    from training.datasets.loaders.segmentation_dataset import build_segmentation_dataloaders
    from training.evaluation.validation import run_segmentation_validation

    ds_cfg = config["dataset"]
    if not ds_cfg.get("train_images_dir"):
        raise ValueError("dataset.train_images_dir must be set in segmentation.yaml")

    exp_cfg = config.get("experiment", {})
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    seed = exp_cfg.get("seed", 42)
    random.seed(seed)
    torch.manual_seed(seed)

    output_dir = Path(exp_cfg.get("output_dir", "training/experiments/segmentation_v1"))
    output_dir.mkdir(parents=True, exist_ok=True)

    device_str = train_cfg.get("device", "auto")
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu"))

    num_classes = len(ds_cfg.get("classes", [])) or 8
    arch = model_cfg.get("architecture", "unet")
    encoder = model_cfg.get("encoder", "resnet34")
    pretrained = "imagenet" if model_cfg.get("pretrained_encoder", True) else None

    if arch == "unet":
        model = smp.Unet(encoder_name=encoder, encoder_weights=pretrained, classes=num_classes, activation=None)
    elif arch == "deeplabv3":
        model = smp.DeepLabV3Plus(encoder_name=encoder, encoder_weights=pretrained, classes=num_classes, activation=None)
    else:
        raise ValueError(f"Unsupported architecture: {arch}. Use 'unet' or 'deeplabv3'.")

    model = model.to(device)
    train_loader, val_loader = build_segmentation_dataloaders(config)

    optimizer = AdamW(model.parameters(), lr=train_cfg.get("learning_rate", 1e-4), weight_decay=train_cfg.get("weight_decay", 1e-4))
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg.get("epochs", 80))
    criterion = smp.losses.DiceLoss(mode="multiclass")

    best_iou = 0.0
    best_ckpt = output_dir / "best_model.pth"
    epochs = train_cfg.get("epochs", 80)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].long().to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        summary = run_segmentation_validation(model, val_loader, str(device), num_classes, epoch, epoch_loss / max(len(train_loader), 1))
        logger.info("Epoch %d/%d — %s", epoch, epochs, summary)

        if summary["mean_iou"] > best_iou:
            best_iou = summary["mean_iou"]
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "best_iou": best_iou}, best_ckpt)

    export_cfg = config.get("export", {})
    onnx_exported = False
    if export_cfg.get("onnx", False):
        import torch.onnx
        dummy = torch.randn(1, 3, ds_cfg.get("image_size", 512), ds_cfg.get("image_size", 512)).to(device)
        onnx_path = output_dir / "best_model.onnx"
        torch.onnx.export(model, dummy, str(onnx_path), opset_version=export_cfg.get("onnx_opset", 17), input_names=["image"], output_names=["mask"])
        onnx_exported = True

    return {
        "status": "completed",
        "experiment": exp_cfg.get("name"),
        "best_iou": round(best_iou, 4),
        "checkpoint": str(best_ckpt),
        "onnx_exported": onnx_exported,
    }
