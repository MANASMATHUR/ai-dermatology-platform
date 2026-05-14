#!/usr/bin/env python3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.ai.training.train_skin_segmentation import main  # noqa: E402

if __name__ == "__main__":
    main()
