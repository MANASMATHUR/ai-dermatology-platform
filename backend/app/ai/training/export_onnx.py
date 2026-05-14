"""ONNX export hook — requires trained torch model + matching dummy input."""
from __future__ import annotations

import argparse
from pathlib import Path

from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("export_onnx")


def main() -> None:
    p = argparse.ArgumentParser(description="Export ONNX (stub — wire torch model + dummy input)")
    p.add_argument("--task", type=str, required=True)
    args = p.parse_args()
    logger.warning("export_onnx_stub task=%s — implement torch.onnx.export for your architecture.", args.task)
    raise SystemExit(2)


if __name__ == "__main__":
    main()
