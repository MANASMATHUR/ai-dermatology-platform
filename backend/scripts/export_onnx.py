"""export_onnx.py — Export trained PyTorch models to ONNX format."""
from __future__ import annotations
import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def export_pytorch_to_onnx(
    model_path: str,
    output_path: str,
    input_shape: tuple[int, int, int, int] = (1, 3, 512, 512),
    opset: int = 17,
) -> str:
    """
    Export a saved PyTorch checkpoint to ONNX.

    Args:
        model_path: Path to .pth checkpoint (must contain 'model_state').
        output_path: Destination .onnx file path.
        input_shape: NCHW input tensor shape.
        opset: ONNX opset version.

    Returns:
        Path to exported ONNX file.

    Raises:
        FileNotFoundError: if model_path does not exist.
        ImportError: if PyTorch is not installed.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required. pip install torch") from exc

    ckpt_path = Path(model_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}\n"
            "Train a model first using the training scripts."
        )

    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "model_state" not in ckpt:
        raise ValueError(f"Checkpoint does not contain 'model_state' key: {list(ckpt.keys())}")

    # The model architecture must be reconstructed before loading state dict.
    # This script expects the caller to pass a model instance via --arch flag.
    raise NotImplementedError(
        "export_onnx.py requires the model architecture to be specified.\n"
        "Use the trainer's built-in ONNX export by setting 'export.onnx: true' in your config YAML,\n"
        "or call model.export(format='onnx') directly from the trainer."
    )


def export_yolo_to_onnx(model_path: str, output_dir: str, opset: int = 17) -> str:
    """Export a YOLO model to ONNX using Ultralytics."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("ultralytics is required. pip install ultralytics") from exc

    if not Path(model_path).exists():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")

    model = YOLO(model_path)
    exported = model.export(format="onnx", opset=opset)
    logger.info("YOLO ONNX exported: %s", exported)
    return str(exported)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--model", required=True, help="Path to model weights (.pt or .pth)")
    parser.add_argument("--output", default="", help="Output ONNX path (YOLO: auto-named)")
    parser.add_argument("--type", choices=["yolo", "pytorch"], default="yolo")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    if args.type == "yolo":
        result = export_yolo_to_onnx(args.model, args.output or ".", args.opset)
        print(f"Exported: {result}")
    else:
        result = export_pytorch_to_onnx(args.model, args.output, opset=args.opset)
        print(f"Exported: {result}")
