"""Aging proxy training entry (optional future model)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from backend.app.ai.config.model_paths import datasets_dir, repo_root
from backend.app.ai.training.common import load_yaml


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=str(repo_root() / "configs" / "ai" / "aging_train.yaml"))
    args = p.parse_args()
    if not Path(args.config).is_file():
        print(f"Missing config: {args.config}", file=sys.stderr)
        raise SystemExit(1)
    _ = load_yaml(Path(args.config))
    img_dir = datasets_dir() / "raw" / "aging_wrinkles" / "images"
    if not img_dir.is_dir() or not any(img_dir.iterdir()):
        print("Dataset missing: datasets/raw/aging_wrinkles/images/", file=sys.stderr)
        raise SystemExit(1)
    print("Dataset present — add regression / ranking head as needed.")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
