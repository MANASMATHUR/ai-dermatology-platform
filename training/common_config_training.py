"""Shared config-driven training entrypoint helpers.

These scripts validate dataset/config shape and then call the optional framework
trainer only when the user explicitly runs the command.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import yaml


def load_config() -> dict[str, Any]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    path = Path(args.config)
    if not path.is_file():
        raise SystemExit(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    cfg["_config_path"] = str(path)
    return cfg


def validate_dataset(cfg: dict[str, Any], *, task: str) -> Path:
    ds = cfg.get("dataset") or {}
    root = Path(ds.get("root", ""))
    if not root.is_absolute():
        root = Path.cwd() / root
    if not root.exists():
        raise SystemExit(f"{task}: dataset root is missing: {root}")
    required = ds.get("required_files", [])
    missing = [str(root / rel) for rel in required if not (root / rel).exists()]
    if missing:
        raise SystemExit(f"{task}: dataset format invalid; missing required paths: {missing}")
    return root


def set_seed(cfg: dict[str, Any]) -> int:
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    return seed


def write_training_manifest(cfg: dict[str, Any], *, task: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "task": task,
        "config_path": cfg.get("_config_path"),
        "seed": cfg.get("seed", 42),
        "dataset": cfg.get("dataset"),
        "augmentations": cfg.get("augmentations"),
        "metrics": cfg.get("metrics"),
        "checkpoint": cfg.get("checkpoint"),
        "onnx_export": cfg.get("onnx_export"),
        "status": "validated",
    }
    path = output_dir / "training_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def run_validation_only(task: str) -> None:
    cfg = load_config()
    set_seed(cfg)
    validate_dataset(cfg, task=task)
    out = Path(cfg.get("checkpoint", {}).get("output_dir", f"models/checkpoints/{task}"))
    manifest = write_training_manifest(cfg, task=task, output_dir=out)
    print(f"{task}: dataset/config validation passed. Manifest written to {manifest}")
    print("Training is not started automatically by validation helpers; wire/run the trainer command intentionally.")
