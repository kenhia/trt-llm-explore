"""KServe v2 API helpers — model load/unload, health checks, VRAM verification."""

import subprocess
import sys
import time

import requests

from src.common import MULTIMODAL_PIPELINE_NAMES, PIPELINE_NAMES, format_error

TRITON_URL = "http://localhost:8000"


def is_server_healthy() -> bool:
    """Check if Triton server is healthy."""
    try:
        resp = requests.get(f"{TRITON_URL}/v2/health/ready", timeout=5)
        return resp.status_code == 200
    except requests.ConnectionError:
        return False


def is_model_ready(model_name: str) -> bool:
    """Check if a specific model is loaded and ready."""
    try:
        resp = requests.get(f"{TRITON_URL}/v2/models/{model_name}/ready", timeout=5)
        return resp.status_code == 200
    except requests.ConnectionError:
        return False


def get_available_vram_gb() -> float | None:
    """Query nvidia-smi for available VRAM in GB.

    Returns None if nvidia-smi is not available.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return None
        # First GPU's free memory in MiB
        free_mib = float(result.stdout.strip().split("\n")[0])
        return free_mib / 1024.0
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        return None


def load_model(
    model_key: str,
    expected_vram_gb: int | None = None,
    *,
    is_vision: bool = False,
) -> None:
    """Load a model's pipeline components in dependency order.

    Checks VRAM availability if expected_vram_gb is provided.
    Vision models use the multimodal pipeline (no tensorrt_llm_bls).
    """
    if not is_server_healthy():
        print(
            format_error(
                "Triton server is not healthy",
                hint="Start it with: just up",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    # VRAM availability check (Constitution Principle III)
    if expected_vram_gb is not None:
        available = get_available_vram_gb()
        if available is not None and available < expected_vram_gb:
            print(
                format_error(
                    f"Insufficient VRAM: {available:.1f} GB free, "
                    f"{expected_vram_gb} GB required for {model_key}",
                    hint=(
                        "If another model is loaded, unload it first: "
                        "just unload <model-key>. NOTE: TRT-LLM does not return "
                        "freed VRAM to the OS on unload (cudaMallocAsync pool "
                        "retention), so an in-place unload->load can still OOM. "
                        "For a reliable single-GPU swap, restart the backend: "
                        f"just swap {model_key}  (or: just restart && "
                        f"just load {model_key})."
                    ),
                ),
                file=sys.stderr,
            )
            sys.exit(1)

    pipeline_names = MULTIMODAL_PIPELINE_NAMES if is_vision else PIPELINE_NAMES
    for pipeline in pipeline_names:
        component = f"{pipeline}_{model_key}"
        print(f"Loading {component}...")

        resp = requests.post(
            f"{TRITON_URL}/v2/repository/models/{component}/load",
            json={},
            timeout=60,
        )

        if resp.status_code != 200:
            print(
                format_error(
                    f"Failed to load {component}: HTTP {resp.status_code}",
                    hint=f"Check that model repo exists for {model_key}",
                ),
                file=sys.stderr,
            )
            sys.exit(1)

        # Wait for component to be ready
        for _ in range(30):
            if is_model_ready(component):
                break
            time.sleep(1)
        else:
            print(
                format_error(f"Timeout waiting for {component} to be ready"),
                file=sys.stderr,
            )
            sys.exit(1)

        print(f"  {component} ready")

    print(f"\nModel {model_key} loaded successfully")


def unload_model(model_key: str, *, is_vision: bool = False) -> None:
    """Unload a model's pipeline components in reverse dependency order."""
    if not is_server_healthy():
        print(
            format_error(
                "Triton server is not healthy",
                hint="Start it with: just up",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    pipeline_names = MULTIMODAL_PIPELINE_NAMES if is_vision else PIPELINE_NAMES
    for pipeline in reversed(pipeline_names):
        component = f"{pipeline}_{model_key}"
        print(f"Unloading {component}...")

        resp = requests.post(
            f"{TRITON_URL}/v2/repository/models/{component}/unload",
            json={},
            timeout=30,
        )

        if resp.status_code != 200:
            print(f"  Warning: {component} unload returned HTTP {resp.status_code}")
        else:
            print(f"  {component} unloaded")

    print(f"\nModel {model_key} unloaded")


def get_loaded_models() -> list[str] | None:
    """Query Triton repository index for loaded model keys.

    Returns a deduplicated list of model keys (without pipeline prefixes)
    for models in READY state. Returns None if Triton is unreachable.
    """
    try:
        resp = requests.post(
            f"{TRITON_URL}/v2/repository/index",
            json={},
            timeout=5,
        )
        if resp.status_code != 200:
            return None
    except requests.ConnectionError:
        return None

    # Each entry has name, version, state, reason
    all_pipelines = sorted(
        set(PIPELINE_NAMES + MULTIMODAL_PIPELINE_NAMES), key=len, reverse=True
    )
    loaded_keys: set[str] = set()

    for entry in resp.json():
        if entry.get("state") != "READY":
            continue
        name = entry.get("name", "")
        # Extract model key by stripping pipeline prefix (longest match first)
        for pipeline in all_pipelines:
            prefix = f"{pipeline}_"
            if name.startswith(prefix):
                loaded_keys.add(name[len(prefix) :])
                break

    return sorted(loaded_keys)


def get_co_resident_models(target_model_key: str) -> list[str] | None:
    """Get list of loaded models excluding the target model.

    Returns None if Triton is unreachable.
    """
    loaded = get_loaded_models()
    if loaded is None:
        return None
    return [k for k in loaded if k != target_model_key]


def registry_status() -> None:
    """Print lifecycle state table for all registered models."""
    from src.common import resolve_trtllm_home
    from src.registry import load_registry

    models = load_registry()
    trtllm_home = resolve_trtllm_home()

    # Check Triton availability
    triton_up = is_server_healthy()
    loaded_models = get_loaded_models() if triton_up else None

    # Print header
    print(f"{'MODEL':<30} {'BUILT':<6} {'SETUP':<6} {'LOADED':<8} RESPONSIVE")

    for key in sorted(models):
        # BUILT: engine directory exists with files
        engine_dir = trtllm_home / "engines" / key
        built = "yes" if engine_dir.is_dir() and any(engine_dir.iterdir()) else "no"

        # SETUP: model_repo pipeline directory exists
        repo_dir = trtllm_home / "model_repo" / f"ensemble_{key}"
        setup = "yes" if repo_dir.is_dir() else "no"

        # LOADED and RESPONSIVE
        if loaded_models is None:
            loaded_str = "N/A"
            responsive_str = "N/A"
        elif key in loaded_models:
            loaded_str = "yes"
            # Check responsiveness via model ready endpoint
            ensemble_name = f"ensemble_{key}"
            responsive_str = "yes" if is_model_ready(ensemble_name) else "no"
        else:
            loaded_str = "no"
            responsive_str = "-"

        print(f"{key:<30} {built:<6} {setup:<6} {loaded_str:<8} {responsive_str}")

    if not triton_up:
        print("\n(Triton server is not running — loaded/responsive states unavailable)")


def main() -> None:
    """CLI entry point for load/unload/registry-status commands."""
    if len(sys.argv) < 2:
        print(
            "Usage: triton_client.py <load|unload|registry-status> [model-key]",
            file=sys.stderr,
        )
        sys.exit(1)

    command = sys.argv[1]

    if command == "registry-status":
        registry_status()
        return

    if len(sys.argv) < 3:
        print(f"Usage: triton_client.py {command} <model-key>", file=sys.stderr)
        sys.exit(1)

    model_key = sys.argv[2]

    if command == "load":
        # Load registry to get expected_vram_gb and capabilities
        from src.registry import load_registry

        models = load_registry()
        config = models.get(model_key)
        expected_vram = config.get("expected_vram_gb") if config else None
        vision = "vision" in config.get("capabilities", []) if config else False
        load_model(model_key, expected_vram_gb=expected_vram, is_vision=vision)
    elif command == "unload":
        from src.registry import load_registry

        models = load_registry()
        config = models.get(model_key)
        vision = "vision" in config.get("capabilities", []) if config else False
        unload_model(model_key, is_vision=vision)
    else:
        print(format_error(f"Unknown command: {command}"), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
