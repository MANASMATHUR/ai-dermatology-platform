"""Train/val/test list writer (reproducible)."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from backend.app.ai.config.ai_settings import get_ai_settings
from backend.app.ai.config.model_paths import datasets_dir, repo_root
from backend.app.ai.utils.errors import AIUserError
from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("dataset_splitter")


def split_task(task: str, image_subdir: str = "images", pattern: str = "*.jpg") -> None:
    s = get_ai_settings()
    img_dir = datasets_dir() / "raw" / task / image_subdir
    if not img_dir.is_dir():
        raise AIUserError(f"Missing {img_dir.relative_to(repo_root())}")
    files = sorted({p.stem for p in img_dir.glob(pattern)} | {p.stem for p in img_dir.glob("*.png")})
    if not files:
        raise AIUserError(f"No images found under {img_dir}")
    rng = random.Random(s.SPLIT_SEED)
    rng.shuffle(files)
    n = len(files)
    n_test = max(1, int(n * s.TRAIN_TEST_RATIO))
    n_val = max(1, int(n * s.TRAIN_VAL_RATIO))
    n_train = max(1, n - n_val - n_test)
    train = files[:n_train]
    val = files[n_train : n_train + n_val]
    test = files[n_train + n_val :]
    out_root = datasets_dir() / "splits" / task
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (out_root / "val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    (out_root / "test.txt").write_text("\n".join(test) + "\n", encoding="utf-8")
    logger.info("split_written task=%s train=%d val=%d test=%d", task, len(train), len(val), len(test))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, required=True)
    p.add_argument("--images-subdir", type=str, default="images")
    args = p.parse_args()
    split_task(args.task, args.images_subdir)


if __name__ == "__main__":
    main()
