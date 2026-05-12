"""acne_trainer.py — YOLO-based acne detection trainer with config-driven training."""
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


def train_acne_detector(config_path: str) -> dict[str, Any]:
    """
    Train a YOLO acne detection model from a config YAML.
    Raises FileNotFoundError if dataset paths are missing.
    Raises ImportError if ultralytics is not installed.
    """
    config = load_config(config_path)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("ultralytics is required. pip install ultralytics") from exc

    ds_cfg = config["dataset"]
    train_dir = ds_cfg.get("train_dir", "")
    if not train_dir:
        raise ValueError("dataset.train_dir must be set in the config YAML.")
    if not Path(train_dir).exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_dir}\n"
            "Prepare a YOLO-format acne dataset and set dataset.train_dir in acne_detection.yaml"
        )

    exp_cfg = config.get("experiment", {})
    train_cfg = config.get("training", {})
    seed = exp_cfg.get("seed", 42)
    random.seed(seed)

    output_dir = Path(exp_cfg.get("output_dir", "training/experiments/acne_detection_v1"))
    output_dir.mkdir(parents=True, exist_ok=True)

    arch = config.get("model", {}).get("architecture", "yolov8n")
    pretrained = config.get("model", {}).get("pretrained", True)
    model = YOLO(f"{arch}.pt" if pretrained else f"{arch}.yaml")

    device = train_cfg.get("device", "auto")
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    classes = ds_cfg.get("classes", ["papule", "pustule", "nodule", "whitehead", "blackhead", "cystic_acne"])
    val_dir = ds_cfg.get("val_dir") or train_dir
    data_yaml_path = output_dir / "data.yaml"
    with open(data_yaml_path, "w") as f:
        yaml.dump({
            "train": str(Path(train_dir) / "images"),
            "val": str(Path(val_dir) / "images"),
            "nc": len(classes),
            "names": classes,
        }, f)

    model.train(
        data=str(data_yaml_path),
        epochs=train_cfg.get("epochs", 100),
        batch=train_cfg.get("batch_size", 16),
        imgsz=ds_cfg.get("image_size", 640),
        lr0=train_cfg.get("learning_rate", 0.001),
        weight_decay=train_cfg.get("weight_decay", 0.0005),
        warmup_epochs=train_cfg.get("warmup_epochs", 3),
        patience=train_cfg.get("patience", 20),
        device=device,
        seed=seed,
        project=str(output_dir),
        name="run",
        exist_ok=True,
    )

    export_cfg = config.get("export", {})
    onnx_exported = False
    if export_cfg.get("onnx", False):
        model.export(format="onnx", opset=export_cfg.get("onnx_opset", 17))
        onnx_exported = True
        logger.info("ONNX exported for acne detector")

    return {
        "status": "completed",
        "experiment": exp_cfg.get("name"),
        "output_dir": str(output_dir),
        "onnx_exported": onnx_exported,
    }
