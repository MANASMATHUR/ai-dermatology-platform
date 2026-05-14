"""Acne training entry — requires populated ``datasets/raw/acne``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from backend.app.ai.config.model_paths import datasets_dir, repo_root
from backend.app.ai.training.common import load_yaml


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=str(repo_root() / "configs" / "ai" / "acne_train.yaml"))
    args = p.parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        print(f"Missing config: {cfg_path}", file=sys.stderr)
        raise SystemExit(1)
    _ = load_yaml(cfg_path)
    img_dir = datasets_dir() / "raw" / "acne" / "images"
    if not img_dir.is_dir() or not any(img_dir.iterdir()):
        print(
            "Dataset missing: add images under datasets/raw/acne/images/ and labels under datasets/raw/acne/labels/.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print("Dataset present — wire Ultralytics YOLO train loop here (see configs/ai/acne_train.yaml).")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
