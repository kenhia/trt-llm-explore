"""Shared utilities for trt-llm-explore harness."""

import os
import sys
from pathlib import Path

# Architecture-to-converter-script mapping (paths inside Triton 25.05 container)
CONVERTER_PATHS: dict[str, str] = {
    "llama": "/app/examples/llama/convert_checkpoint.py",
    "qwen": "/app/examples/qwen/convert_checkpoint.py",
    "phi": "/app/examples/phi/convert_checkpoint.py",
}

TRITON_IMAGE = "nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3"

# Unified quantization script (replaces per-arch converters for quantized builds)
QUANTIZE_SCRIPT = "/app/examples/quantization/quantize.py"

# Valid quantization values for model registry
VALID_QUANT_VALUES = {"none", "fp8", "int4_awq"}

PIPELINE_NAMES = [
    "preprocessing",
    "tensorrt_llm",
    "postprocessing",
    "tensorrt_llm_bls",
    "ensemble",
]

MULTIMODAL_PIPELINE_NAMES = [
    "preprocessing",
    "tensorrt_llm",
    "postprocessing",
    "multimodal_encoders",
    "ensemble",
]


def resolve_trtllm_home() -> Path:
    """Resolve and validate $TRTLLM_HOME environment variable.

    Returns the path as a Path object. Exits with error if not set or
    not an existing directory.
    """
    value = os.environ.get("TRTLLM_HOME")
    if not value:
        print(
            format_error(
                "$TRTLLM_HOME is not set",
                hint="Export TRTLLM_HOME to the shared TRT-LLM data directory, "
                "e.g. export TRTLLM_HOME=/ai/trtllm-poc",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    path = Path(value)
    if not path.is_dir():
        print(
            format_error(
                f"$TRTLLM_HOME points to nonexistent directory: {value}",
                hint="Create the directory or update $TRTLLM_HOME",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    return path


def format_error(message: str, *, hint: str | None = None) -> str:
    """Format an error message with optional hint."""
    result = f"ERROR: {message}"
    if hint:
        result += f"\n  Hint: {hint}"
    return result


def get_vram_usage() -> tuple[int, int]:
    """Query nvidia-smi for current VRAM usage.

    Returns (used_mb, total_mb). Returns (0, 0) if nvidia-smi is unavailable.
    """
    import subprocess

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        line = result.stdout.strip().split("\n")[0]
        used, total = line.split(",")
        return int(used.strip()), int(total.strip())
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return 0, 0


def compute_percentiles(values: list[float]) -> dict[str, float]:
    """Compute mean, p50, p95, p99 from a list of float values.

    Raises ValueError if values is empty.
    """
    if not values:
        raise ValueError("Cannot compute percentiles of empty list")

    import statistics

    sorted_vals = sorted(values)
    n = len(sorted_vals)
    return {
        "mean": statistics.mean(sorted_vals),
        "p50": _interpolated_percentile(sorted_vals, n, 50),
        "p95": _interpolated_percentile(sorted_vals, n, 95),
        "p99": _interpolated_percentile(sorted_vals, n, 99),
    }


def _interpolated_percentile(sorted_data: list[float], n: int, p: float) -> float:
    """Calculate interpolated p-th percentile from pre-sorted data."""
    if n == 1:
        return sorted_data[0]
    k = (p / 100.0) * (n - 1)
    f = int(k)
    c = k - f
    if f + 1 < n:
        return sorted_data[f] + c * (sorted_data[f + 1] - sorted_data[f])
    return sorted_data[f]
