#!/usr/bin/env python3
"""CLI: validate datasets → validation_report.json"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.ai.data.dataset_validator import main  # noqa: E402

if __name__ == "__main__":
    main()
