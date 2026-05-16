"""Train the skin type LightGBM classifier from image-folder labels."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ai.config.model_paths import registry_json_path, repo_root  # noqa: E402
from backend.app.ai.features.skin_type_features import (  # noqa: E402
    extract_skin_type_features_from_path,
    feature_schema_metadata,
    image_files,
    skin_type_feature_names,
)
from backend.app.ai.training.common import load_yaml  # noqa: E402


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else repo_root() / p


def _normalize_label(label: str) -> str:
    return label.strip().lower().replace("_", "-")


def _split_from_path(path: Path) -> str | None:
    parts = path.parts
    for split in ("train", "valid", "test"):
        if split in parts:
            return split
    return None


def _load_samples(dataset_root: Path) -> dict[str, list[tuple[Path, str]]]:
    samples: dict[str, list[tuple[Path, str]]] = {"train": [], "valid": [], "test": []}
    for image_path in image_files(dataset_root):
        split = _split_from_path(image_path)
        if split is None:
            continue
        label = _normalize_label(image_path.parent.name)
        samples[split].append((image_path, label))
    return samples


def _counts(samples: dict[str, list[tuple[Path, str]]]) -> dict[str, Any]:
    by_split: dict[str, Any] = {}
    for split, rows in samples.items():
        counter = Counter(label for _, label in rows)
        by_split[split] = {"total": len(rows), "by_class": dict(sorted(counter.items()))}
    return by_split


def _extract_matrix(rows: list[tuple[Path, str]], label_to_id: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    feature_names = skin_type_feature_names()
    x_rows: list[list[float]] = []
    y_rows: list[int] = []
    failures: list[str] = []
    for path, label in rows:
        try:
            features = extract_skin_type_features_from_path(path)
        except Exception as exc:
            failures.append(f"{path.name}: {type(exc).__name__}")
            continue
        x_rows.append([features[name] for name in feature_names])
        y_rows.append(label_to_id[label])
    if failures:
        raise RuntimeError(f"Feature extraction failed for {len(failures)} images; first failure: {failures[0]}")
    return np.asarray(x_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int64)


def _metrics(model: Any, x: np.ndarray, y: np.ndarray, classes: list[str]) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, log_loss

    pred = model.predict(x)
    proba = model.predict_proba(x)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "log_loss": float(log_loss(y, proba, labels=list(range(len(classes))))),
    }


def _update_registry(weights_path: Path, metadata_path: Path, classes: list[str]) -> None:
    registry_path = registry_json_path()
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.is_file() else {}
    entry = registry.get("skin_type_classification") if isinstance(registry.get("skin_type_classification"), dict) else {}
    entry.update(
        {
            "task": "classification",
            "preferred_runtime": "lightgbm",
            "framework": "lightgbm",
            "weights_path": str(weights_path.relative_to(repo_root())),
            "metadata_path": str(metadata_path.relative_to(repo_root())),
            "classes": classes,
            "required": False,
        }
    )
    registry["skin_type_classification"] = entry
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(repo_root() / "configs" / "training" / "skin_type_lightgbm.yaml"))
    args = parser.parse_args()

    cfg_path = _resolve_repo_path(args.config)
    cfg = load_yaml(cfg_path)
    dataset_cfg = cfg.get("dataset") or {}
    if dataset_cfg.get("format") != "image_folder_feature_extraction":
        raise SystemExit("Skin type LightGBM training requires image_folder_feature_extraction format")

    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise SystemExit("lightgbm is required to train the skin type classifier") from exc

    dataset_root = _resolve_repo_path(dataset_cfg.get("root", ""))
    missing = [rel for rel in dataset_cfg.get("required_files", []) if not (dataset_root / rel).exists()]
    if missing:
        raise SystemExit(f"Dataset missing required folders: {missing}")

    samples = _load_samples(dataset_root)
    if not samples["train"] or not samples["valid"] or not samples["test"]:
        raise SystemExit(f"Train/valid/test splits must be non-empty: {_counts(samples)}")

    labels = sorted({label for rows in samples.values() for _, label in rows})
    label_to_id = {label: index for index, label in enumerate(labels)}
    split_counts = _counts(samples)
    print(
        json.dumps(
            {
                "status": "feature_extraction_started",
                "dataset_root": str(dataset_root.relative_to(repo_root())),
                "classes": labels,
                "counts": split_counts,
            },
            sort_keys=True,
        )
    )

    x_train, y_train = _extract_matrix(samples["train"], label_to_id)
    x_valid, y_valid = _extract_matrix(samples["valid"], label_to_id)
    x_test, y_test = _extract_matrix(samples["test"], label_to_id)

    class_counts = Counter(y_train.tolist())
    total = len(y_train)
    weights = {cls_id: total / (len(labels) * count) for cls_id, count in class_counts.items()}
    sample_weight = np.asarray([weights[int(label)] for label in y_train], dtype=np.float32)

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(labels),
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=int(cfg.get("seed", 42)),
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(
        x_train,
        y_train,
        sample_weight=sample_weight,
        eval_set=[(x_valid, y_valid)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    checkpoint_dir = _resolve_repo_path((cfg.get("checkpoint") or {}).get("output_dir", "models/checkpoints/skin_type_lightgbm"))
    weights_path = repo_root() / "models" / "weights" / "skin_type" / "lightgbm_skin_type.txt"
    metadata_path = weights_path.with_suffix(".metadata.json")
    schema_path = checkpoint_dir / "feature_schema.json"
    summary_path = checkpoint_dir / "training_summary.json"
    for path in (checkpoint_dir, weights_path.parent):
        path.mkdir(parents=True, exist_ok=True)

    model.booster_.save_model(str(weights_path))
    schema = feature_schema_metadata()
    metadata = {
        "classes": labels,
        "label_to_id": label_to_id,
        "feature_names": schema["feature_names"],
        "feature_groups": schema["feature_groups"],
        "model_path": str(weights_path.relative_to(repo_root())),
        "dataset_root": str(dataset_root.relative_to(repo_root())),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    schema_path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    metrics = {
        "train": _metrics(model, x_train, y_train, labels),
        "valid": _metrics(model, x_valid, y_valid, labels),
        "test": _metrics(model, x_test, y_test, labels),
    }
    _update_registry(weights_path, metadata_path, labels)
    summary = {
        "status": "completed",
        "dataset_root": str(dataset_root.relative_to(repo_root())),
        "classes": labels,
        "counts": split_counts,
        "feature_count": len(schema["feature_names"]),
        "feature_names": schema["feature_names"],
        "metrics": metrics,
        "best_iteration": int(getattr(model, "best_iteration_", 0) or 0),
        "model_path": str(weights_path.relative_to(repo_root())),
        "metadata_path": str(metadata_path.relative_to(repo_root())),
        "feature_schema_path": str(schema_path.relative_to(repo_root())),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
