"""optimize_tensorrt.py — Convert ONNX models to TensorRT engines."""
from __future__ import annotations
import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def optimize_onnx_to_trt(
    onnx_path: str,
    output_path: str,
    fp16: bool = True,
    max_batch_size: int = 1,
    workspace_gb: int = 4,
) -> str:
    """
    Convert an ONNX model to a TensorRT engine.

    Requires:
        - NVIDIA GPU with CUDA
        - TensorRT installed (pip install tensorrt or via NVIDIA SDK)
        - pycuda (pip install pycuda)

    Raises:
        FileNotFoundError: if onnx_path does not exist.
        ImportError: if TensorRT or pycuda are not installed.
    """
    if not Path(onnx_path).exists():
        raise FileNotFoundError(
            f"ONNX model not found: {onnx_path}\n"
            "Export the model to ONNX first using export_onnx.py or trainer config."
        )

    try:
        import tensorrt as trt
    except ImportError as exc:
        raise ImportError(
            "TensorRT is required for this script.\n"
            "Install via NVIDIA TensorRT SDK: https://developer.nvidia.com/tensorrt\n"
            "Or: pip install tensorrt (requires compatible CUDA/GPU)"
        ) from exc

    try:
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401
    except ImportError as exc:
        raise ImportError("pycuda is required. pip install pycuda") from exc

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"ONNX parse failed:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))

    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        logger.info("FP16 precision enabled")

    profile = builder.create_optimization_profile()
    input_tensor = network.get_input(0)
    shape = input_tensor.shape
    h, w = shape[2], shape[3]
    profile.set_shape(input_tensor.name, (1, 3, h, w), (max_batch_size, 3, h, w), (max_batch_size, 3, h, w))
    config.add_optimization_profile(profile)

    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        raise RuntimeError("TensorRT engine build failed.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(engine_bytes)

    logger.info("TensorRT engine saved: %s", out_path)
    return str(out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert ONNX to TensorRT engine")
    parser.add_argument("--onnx", required=True, help="Path to input ONNX model")
    parser.add_argument("--output", required=True, help="Output .trt engine path")
    parser.add_argument("--fp16", action="store_true", default=True, help="Enable FP16 precision")
    parser.add_argument("--batch", type=int, default=1, help="Max batch size")
    parser.add_argument("--workspace", type=int, default=4, help="Workspace size in GB")
    args = parser.parse_args()

    result = optimize_onnx_to_trt(args.onnx, args.output, fp16=args.fp16, max_batch_size=args.batch, workspace_gb=args.workspace)
    print(f"Engine saved: {result}")
