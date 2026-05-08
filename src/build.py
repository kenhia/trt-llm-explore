"""Engine build orchestration — Docker-based TRT-LLM engine builds."""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.common import (
    CONVERTER_PATHS,
    QUANTIZE_SCRIPT,
    TRITON_IMAGE,
    format_error,
    resolve_trtllm_home,
)
from src.registry import load_registry, validate_model


def is_serving_container_running() -> bool:
    """Check if the Triton serving container is currently running."""
    result = subprocess.run(
        ["docker", "compose", "ps", "--status", "running", "--quiet"],
        capture_output=True,
        text=True,
    )
    return bool(result.stdout.strip())


def _fix_ownership(trtllm_home: Path, subpath: str) -> None:
    """Fix ownership of container-created files to match the current user."""
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{trtllm_home}:/workspace/trtllm",
            TRITON_IMAGE,
            "chown",
            "-R",
            uid_gid,
            f"/workspace/trtllm/{subpath}",
        ],
        check=False,
    )


def download_weights(model_key: str, config: dict, trtllm_home: Path) -> Path:
    """Download HuggingFace weights if not already present.

    Returns the path to the weights directory.
    """
    weights_dir = trtllm_home / "models" / model_key
    if weights_dir.is_dir() and any(weights_dir.iterdir()):
        print(f"Weights already present at {weights_dir}")
        return weights_dir

    print(f"Downloading weights for {config['hf_repo']}...")
    weights_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{trtllm_home}:/workspace/trtllm",
    ]

    # Pass HF_TOKEN for gated models
    if config["gated"]:
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            print(
                format_error(
                    f"Model '{model_key}' is gated but HF_TOKEN is not set",
                    hint="Export HF_TOKEN with your HuggingFace access token",
                ),
                file=sys.stderr,
            )
            sys.exit(1)
        cmd.extend(["-e", f"HF_TOKEN={hf_token}"])

    container_weights = f"/workspace/trtllm/models/{model_key}"
    cmd.extend(
        [
            TRITON_IMAGE,
            "bash",
            "-c",
            f"pip install -q 'huggingface_hub[hf_xet]' && "
            f"huggingface-cli download {config['hf_repo']} "
            f"--local-dir {container_weights}"
            + (" --token $HF_TOKEN" if config["gated"] else ""),
        ]
    )

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(
            format_error(f"Failed to download weights for {model_key}"),
            file=sys.stderr,
        )
        sys.exit(1)

    return weights_dir


def run_converter(model_key: str, config: dict, trtllm_home: Path) -> Path:
    """Run the architecture-appropriate checkpoint converter inside the container.

    Returns the checkpoint output directory.
    """
    converter = CONVERTER_PATHS[config["architecture"]]
    container_model_dir = f"/workspace/trtllm/models/{model_key}"
    container_ckpt_dir = f"/workspace/trtllm/engines/{model_key}/ckpt"

    print(f"Converting checkpoint with {converter}...")

    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--ipc=host",
        "--ulimit",
        "memlock=-1",
        "--ulimit",
        "stack=67108864",
        "-v",
        f"{trtllm_home}:/workspace/trtllm",
        TRITON_IMAGE,
        "python3",
        converter,
        "--model_dir",
        container_model_dir,
        "--output_dir",
        container_ckpt_dir,
        "--dtype",
        config["dtype"],
    ]

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(
            format_error(f"Checkpoint conversion failed for {model_key}"),
            file=sys.stderr,
        )
        sys.exit(1)

    return trtllm_home / "engines" / model_key / "ckpt"


def run_quantize(model_key: str, config: dict, trtllm_home: Path) -> Path:
    """Run the unified quantize.py inside the Triton container.

    Handles both FP8 and INT4 AWQ quantization. Replaces convert_checkpoint.py
    for quantized builds.

    Returns the quantized checkpoint output directory.
    """
    container_model_dir = f"/workspace/trtllm/models/{model_key}"
    container_ckpt_dir = f"/workspace/trtllm/engines/{model_key}/ckpt"

    # Determine calibration size: explicit from registry or default per format
    default_calib = 512 if config["quant"] == "fp8" else 32
    calib_size = str(config.get("calib_size", default_calib))

    print(f"Quantizing with {QUANTIZE_SCRIPT} (format={config['quant']})...")

    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--ipc=host",
        "--ulimit",
        "memlock=-1",
        "--ulimit",
        "stack=67108864",
        "-v",
        f"{trtllm_home}:/workspace/trtllm",
        TRITON_IMAGE,
        "bash",
        "-c",
        "pip install -q 'huggingface_hub[hf_xet]' && python3 "
        + QUANTIZE_SCRIPT
        + " --model_dir "
        + container_model_dir
        + " --dtype "
        + config["dtype"]
        + " --qformat "
        + config["quant"]
        + " --output_dir "
        + container_ckpt_dir
        + " --calib_size "
        + calib_size
        + " --tp_size 1",
    ]

    # FP8 KV cache — quantize.py encodes this in the checkpoint
    if config["quant"] == "fp8":
        cmd[-1] += " --kv_cache_dtype fp8"

    # Append extra quantize_args from registry
    if "quantize_args" in config:
        cmd[-1] += " " + config["quantize_args"]

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(
            format_error(f"Quantization failed for {model_key}"),
            file=sys.stderr,
        )
        sys.exit(1)

    return trtllm_home / "engines" / model_key / "ckpt"


def run_trtllm_build(model_key: str, config: dict, trtllm_home: Path) -> list[str]:
    """Run trtllm-build inside the container.

    Returns the list of flags used for metadata recording.
    """
    container_ckpt_dir = f"/workspace/trtllm/engines/{model_key}/ckpt"
    container_engine_dir = f"/workspace/trtllm/engines/{model_key}"

    # For vision models, LLM engine goes into a subdirectory
    is_vision = "vision" in config.get("capabilities", [])
    if is_vision:
        container_engine_dir = f"/workspace/trtllm/engines/{model_key}/llm"

    # Use 'auto' gemm plugin for quantized models so TRT-LLM
    # picks FP8/INT4 kernels instead of forcing FP16 dequantization
    gemm_plugin = "auto" if config["quant"] != "none" else config["dtype"]

    build_flags = [
        "--checkpoint_dir",
        container_ckpt_dir,
        "--output_dir",
        container_engine_dir,
        "--gemm_plugin",
        gemm_plugin,
        "--max_batch_size",
        str(config["max_batch_size"]),
        "--max_input_len",
        str(config["max_input_len"]),
        "--max_seq_len",
        str(config["max_seq_len"]),
    ]

    # Vision models need --max_multimodal_len
    if is_vision and "max_multimodal_len" in config:
        build_flags.extend(["--max_multimodal_len", str(config["max_multimodal_len"])])

    print(f"Building TRT-LLM engine for {model_key}...")

    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--ipc=host",
        "--ulimit",
        "memlock=-1",
        "--ulimit",
        "stack=67108864",
        "-v",
        f"{trtllm_home}:/workspace/trtllm",
        TRITON_IMAGE,
        "trtllm-build",
        *build_flags,
    ]

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(
            format_error(f"Engine build failed for {model_key}"),
            file=sys.stderr,
        )
        sys.exit(1)

    return build_flags


def run_vision_encoder_build(model_key: str, config: dict, trtllm_home: Path) -> None:
    """Build the vision encoder engine using build_multimodal_engine.py.

    This is stage 2 of the two-stage vision model build pipeline.
    """
    vision_type = config.get("vision_type", "llava")
    container_model_dir = f"/workspace/trtllm/models/{model_key}"
    container_vision_dir = f"/workspace/trtllm/engines/{model_key}/vision"

    print(f"Building vision encoder for {model_key} (type={vision_type})...")

    # Some vision types need extra pip packages (e.g. qwen2_vl needs qwen-vl-utils).
    # The container ships requirements files for these at /app/all_models/multimodal/.
    requirements_map = {
        "qwen2_vl": "/app/all_models/multimodal/requirements-qwen2vl.txt",
        "llava_onevision": (
            "/app/all_models/multimodal/requirements-llava-onevision.txt"
        ),
        "mllama": "/app/all_models/multimodal/requirements-mllama.txt",
    }

    build_cmd = (
        "python3 /app/examples/multimodal/build_multimodal_engine.py"
        f" --model_type {vision_type}"
        f" --model_path {container_model_dir}"
        f" --output_dir {container_vision_dir}"
    )

    req_file = requirements_map.get(vision_type)
    if req_file:
        shell_cmd = f"pip install -q -r {req_file} && {build_cmd}"
    else:
        shell_cmd = build_cmd

    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--ipc=host",
        "--ulimit",
        "memlock=-1",
        "--ulimit",
        "stack=67108864",
        "-v",
        f"{trtllm_home}:/workspace/trtllm",
        TRITON_IMAGE,
        "bash",
        "-c",
        shell_cmd,
    ]

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(
            format_error(f"Vision encoder build failed for {model_key}"),
            file=sys.stderr,
        )
        sys.exit(1)


def write_build_metadata(
    model_key: str,
    config: dict,
    trtllm_home: Path,
    build_flags: list[str],
    converter: str,
) -> None:
    """Write build_metadata.json alongside the engine."""
    metadata = {
        "model_key": model_key,
        "container_image": TRITON_IMAGE,
        "build_timestamp": datetime.now(timezone.utc).isoformat(),
        "trtllm_build_flags": build_flags,
        "converter_script": converter,
        "quant_format": config.get("quant", "none"),
        "calib_size": config.get("calib_size"),
        "source_checkpoint": str(trtllm_home / "models" / model_key),
        "registry_snapshot": dict(config),
    }

    metadata_path = trtllm_home / "engines" / model_key / "build_metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Build metadata written to {metadata_path}")


def build(model_key: str) -> None:
    """Full engine build pipeline for a model variant."""
    trtllm_home = resolve_trtllm_home()
    models = load_registry()
    config = models.get(model_key)

    if config is None:
        print(
            format_error(f"Model not found in registry: {model_key}"),
            file=sys.stderr,
        )
        sys.exit(1)

    validate_model(model_key, config)

    # Check if serving container is running
    if is_serving_container_running():
        print(
            format_error(
                "Triton serving container is currently running",
                hint="Stop it with 'just down' before building an engine. "
                "Both build and serving require the full GPU.",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    # Check if engine already exists
    engine_dir = trtllm_home / "engines" / model_key
    engine_file = engine_dir / "rank0.engine"
    if engine_file.is_file():
        print(f"Engine already exists at {engine_dir}")
        print("To rebuild, delete the engine directory first.")
        return

    # Download weights if needed
    download_weights(model_key, config, trtllm_home)
    _fix_ownership(trtllm_home, f"models/{model_key}")

    # Run converter or quantizer based on quant setting
    if config["quant"] == "none":
        converter = CONVERTER_PATHS[config["architecture"]]
        run_converter(model_key, config, trtllm_home)
    else:
        converter = QUANTIZE_SCRIPT
        run_quantize(model_key, config, trtllm_home)

    # Run trtllm-build
    build_flags = run_trtllm_build(model_key, config, trtllm_home)
    _fix_ownership(trtllm_home, f"engines/{model_key}")

    # Vision models: build vision encoder (stage 2)
    is_vision = "vision" in config.get("capabilities", [])
    if is_vision:
        run_vision_encoder_build(model_key, config, trtllm_home)
        _fix_ownership(trtllm_home, f"engines/{model_key}")

    # Write metadata
    write_build_metadata(model_key, config, trtllm_home, build_flags, converter)

    print(f"\nEngine build complete: {engine_dir}")


def main() -> None:
    """CLI entry point for build command."""
    if len(sys.argv) < 2:
        print("Usage: build.py <model-key>", file=sys.stderr)
        sys.exit(1)

    build(sys.argv[1])


if __name__ == "__main__":
    main()
