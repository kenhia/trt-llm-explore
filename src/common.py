"""Shared utilities for trt-llm-explore harness."""

import os
import sys
from pathlib import Path

# Architecture-to-converter-script mapping (paths inside Triton 25.05 container)
CONVERTER_PATHS: dict[str, str] = {
    "llama": "/app/examples/llama/convert_checkpoint.py",
    "qwen": "/app/examples/qwen/convert_checkpoint.py",
}

TRITON_IMAGE = "nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3"

PIPELINE_NAMES = [
    "preprocessing",
    "tensorrt_llm",
    "postprocessing",
    "tensorrt_llm_bls",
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
