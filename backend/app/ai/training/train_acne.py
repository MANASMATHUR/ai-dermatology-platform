"""Train the YOLOv8n acne detector from a real YOLO-format dataset."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ai.config.model_paths import registry_json_path, repo_root  # noqa: E402
from backend.app.ai.training.common import load_yaml  # noqa: E402


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = repo_root() / p
    return p


def _count_files(path: Path, suffix: str) -> int:
    return sum(1 for item in path.iterdir() if item.is_file() and item.suffix.lower() == suffix)


def _validate_dataset(cfg: dict[str, Any]) -> tuple[Path, Path, dict[str, int], list[str]]:
    dataset = cfg.get("dataset") or {}
    if dataset.get("format") != "yolo_detection":
        raise ValueError("Acne training requires dataset.format=yolo_detection")

    root = _resolve_repo_path(dataset.get("root", ""))
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    missing = [rel for rel in dataset.get("required_files", []) if not (root / rel).exists()]
    if missing:
        raise FileNotFoundError(f"Dataset missing required paths: {missing}")

    data_yaml = root / "data.yaml"
    data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = data_cfg.get("names") or cfg.get("classes") or []
    if isinstance(names, dict):
        class_names = [str(names[key]) for key in sorted(names)]
    else:
        class_names = [str(name) for name in names]
    if not class_names:
        raise ValueError("YOLO data.yaml must define class names")

    counts = {
        "train_images": _count_files(root / "train" / "images", ".jpg"),
        "train_labels": _count_files(root / "train" / "labels", ".txt"),
        "valid_images": _count_files(root / "valid" / "images", ".jpg"),
        "valid_labels": _count_files(root / "valid" / "labels", ".txt"),
        "test_images": _count_files(root / "test" / "images", ".jpg"),
        "test_labels": _count_files(root / "test" / "labels", ".txt"),
    }
    for split in ("train", "valid", "test"):
        if counts[f"{split}_images"] != counts[f"{split}_labels"]:
            raise ValueError(f"{split} image/label count mismatch: {counts}")
    if counts["train_images"] == 0 or counts["valid_images"] == 0:
        raise ValueError(f"Train and valid splits must be non-empty: {counts}")
    return root, data_yaml, counts, class_names


def _latest_metrics(results_csv: Path) -> dict[str, float | int | str]:
    if not results_csv.is_file():
        return {}
    with results_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    latest = rows[-1]
    metrics: dict[str, float | int | str] = {}
    for key, value in latest.items():
        clean_key = key.strip()
        clean_value = str(value).strip()
        if not clean_value:
            continue
        try:
            parsed: float | int = float(clean_value)
            if clean_key == "epoch":
                parsed = int(parsed)
            metrics[clean_key] = parsed
        except ValueError:
            metrics[clean_key] = clean_value
    return metrics


def _update_registry(weights_path: Path, onnx_path: str | None, class_names: list[str]) -> None:
    registry_path = registry_json_path()
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.is_file() else {}
    entry = registry.get("acne_detection") if isinstance(registry.get("acne_detection"), dict) else {}
    entry.update(
        {
            "task": "object_detection",
            "preferred_runtime": "pytorch",
            "framework": "yolov8n",
            "weights_path": str(weights_path.relative_to(repo_root())),
            "classes": class_names,
            "required": False,
        }
    )
    if onnx_path:
        entry["onnx_path"] = onnx_path
    registry["acne_detection"] = entry
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=str(repo_root() / "configs" / "training" / "acne_yolo.yaml"))
    args = p.parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = repo_root() / cfg_path
    if not cfg_path.is_file():
        print(f"Missing config: {cfg_path}", file=sys.stderr)
        raise SystemExit(1)
    cfg = load_yaml(cfg_path)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print("ultralytics is required to train acne YOLO. Install project training dependencies.", file=sys.stderr)
        raise SystemExit(1) from exc

    try:
        dataset_root, data_yaml, counts, class_names = _validate_dataset(cfg)
    except Exception as exc:
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)

    checkpoint_cfg = cfg.get("checkpoint") or {}
    output_dir = _resolve_repo_path(checkpoint_cfg.get("output_dir", "models/checkpoints/acne_yolo"))
    best_weights_path = _resolve_repo_path(checkpoint_cfg.get("best_weights_path", "models/weights/acne/yolo_acne.pt"))
    output_dir.mkdir(parents=True, exist_ok=True)
    best_weights_path.parent.mkdir(parents=True, exist_ok=True)

    device = cfg.get("device", "auto")
    if device == "auto":
        device = None

    print(
        json.dumps(
            {
                "status": "training_started",
                "dataset_root": str(dataset_root.relative_to(repo_root())),
                "data_yaml": str(data_yaml.relative_to(repo_root())),
                "classes": class_names,
                "counts": counts,
            },
            sort_keys=True,
        )
    )

    model = YOLO(f"{cfg.get('model', 'yolov8n')}.pt")
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": int(cfg.get("epochs", 80)),
        "batch": int(cfg.get("batch_size", 16)),
        "imgsz": int(cfg.get("image_size", 640)),
        "project": str(output_dir),
        "name": "train",
        "exist_ok": True,
        "seed": int(cfg.get("seed", 42)),
        "mosaic": float((cfg.get("augmentations") or {}).get("mosaic", 0.0)),
        "fliplr": float((cfg.get("augmentations") or {}).get("horizontal_flip", 0.5)),
        "plots": True,
    }
    if device is not None:
        train_kwargs["device"] = device
    model.train(**train_kwargs)

    run_dir = output_dir / "train"
    trained_best = run_dir / "weights" / "best.pt"
    if not trained_best.is_file():
        print(f"Training completed but best weights were not found: {trained_best}", file=sys.stderr)
        raise SystemExit(1)
    shutil.copy2(trained_best, best_weights_path)

    export_cfg = cfg.get("onnx_export") or {}
    onnx_output = export_cfg.get("output_path") if export_cfg.get("enabled") else None
    if onnx_output:
        onnx_target = _resolve_repo_path(onnx_output)
        onnx_target.parent.mkdir(parents=True, exist_ok=True)
        best_model = YOLO(str(best_weights_path))
        exported = Path(best_model.export(format="onnx", imgsz=int(cfg.get("image_size", 640))))
        shutil.copy2(exported, onnx_target)

    _update_registry(best_weights_path, onnx_output, class_names)
    metrics = _latest_metrics(run_dir / "results.csv")
    summary = {
        "status": "completed",
        "dataset_root": str(dataset_root.relative_to(repo_root())),
        "classes": class_names,
        "counts": counts,
        "run_dir": str(run_dir.relative_to(repo_root())),
        "best_weights_path": str(best_weights_path.relative_to(repo_root())),
        "onnx_path": onnx_output,
        "metrics": metrics,
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    raise SystemExit(0)


if __name__ == "__main__":
    main()
