"""pigmentation_trainer.py — Classification trainer for pigmentation type detection."""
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


def train_pigmentation_classifier(config_path: str) -> dict[str, Any]:
    """
    Train a pigmentation classification model from a config YAML.
    Raises FileNotFoundError if dataset paths are missing.
    Raises ImportError if PyTorch/torchvision are not installed.
    """
    config = load_config(config_path)

    try:
        import torch
        import torch.nn as nn
        from torch.optim import AdamW
        from torch.optim.lr_scheduler import CosineAnnealingLR
        from torch.utils.data import DataLoader, random_split
        import torchvision.models as tv_models
    except ImportError as exc:
        raise ImportError("PyTorch and torchvision are required. pip install torch torchvision") from exc

    from training.datasets.loaders.pigmentation_dataset import PigmentationDataset
    from training.datasets.augmentations.skin_augmentations import build_train_transforms

    ds_cfg = config["dataset"]
    train_dir = ds_cfg.get("train_dir", "")
    if not train_dir:
        raise ValueError("dataset.train_dir must be set in the config YAML.")

    exp_cfg = config.get("experiment", {})
    train_cfg = config.get("training", {})
    seed = exp_cfg.get("seed", 42)
    random.seed(seed)
    torch.manual_seed(seed)

    output_dir = Path(exp_cfg.get("output_dir", "training/experiments/pigmentation_v1"))
    output_dir.mkdir(parents=True, exist_ok=True)

    device_str = train_cfg.get("device", "auto")
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu"))

    full_dataset = PigmentationDataset(
        root_dir=train_dir,
        image_size=ds_cfg.get("image_size", 224),
        transform=build_train_transforms(config),
        classes=ds_cfg.get("classes"),
    )

    val_split = ds_cfg.get("val_split", 0.2)
    val_size = max(1, int(len(full_dataset) * val_split))
    train_size = len(full_dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size], generator=generator)

    batch_size = train_cfg.get("batch_size", 32)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    num_classes = len(full_dataset.classes)
    model = tv_models.efficientnet_b0(weights="IMAGENET1K_V1")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model = model.to(device)

    class_weights = full_dataset.get_class_weights().to(device) if config.get("class_weights", {}).get("enabled", True) else None
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(model.parameters(), lr=train_cfg.get("learning_rate", 1e-4), weight_decay=train_cfg.get("weight_decay", 1e-4))
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg.get("epochs", 50))

    best_acc = 0.0
    best_ckpt = output_dir / "best_model.pth"
    epochs = train_cfg.get("epochs", 50)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            labels = torch.tensor(batch["label"]).to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                labels = torch.tensor(batch["label"]).to(device)
                correct += (model(images).argmax(dim=1) == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / max(total, 1)
        logger.info("Epoch %d/%d — loss=%.4f val_acc=%.4f", epoch, epochs, epoch_loss / max(len(train_loader), 1), val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "best_acc": best_acc}, best_ckpt)

    export_cfg = config.get("export", {})
    onnx_exported = False
    if export_cfg.get("onnx", False):
        import torch.onnx
        dummy = torch.randn(1, 3, ds_cfg.get("image_size", 224), ds_cfg.get("image_size", 224)).to(device)
        onnx_path = output_dir / "best_model.onnx"
        torch.onnx.export(model, dummy, str(onnx_path), opset_version=export_cfg.get("onnx_opset", 17), input_names=["image"], output_names=["logits"])
        onnx_exported = True

    return {
        "status": "completed",
        "experiment": exp_cfg.get("name"),
        "best_val_accuracy": round(best_acc, 4),
        "checkpoint": str(best_ckpt),
        "onnx_exported": onnx_exported,
    }
