"""TOML model registry — loader, validator, and CLI query commands."""

import sys
import tomllib
from pathlib import Path

from src.common import CONVERTER_PATHS, VALID_QUANT_VALUES, format_error

REQUIRED_FIELDS = [
    "hf_repo",
    "gated",
    "architecture",
    "dtype",
    "quant",
    "max_batch_size",
    "max_input_len",
    "max_seq_len",
    "expected_vram_gb",
    "capabilities",
]

KNOWN_ARCHITECTURES = set(CONVERTER_PATHS.keys())

DEFAULT_REGISTRY = Path("models.toml")


def load_registry(path: Path | None = None) -> dict[str, dict]:
    """Load and parse the TOML model registry.

    Returns a dict of model_key -> model_config.
    Exits on file not found, invalid TOML, or missing [models] section.
    """
    path = path or DEFAULT_REGISTRY

    if not path.is_file():
        print(
            format_error(f"Registry file not found: {path}"),
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        print(
            format_error(f"Invalid TOML in {path}: {e}"),
            file=sys.stderr,
        )
        sys.exit(1)

    if "models" not in data:
        print(
            format_error(
                f"No [models] section found in {path}",
                hint="Registry must contain [models.<key>] sections",
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    return data["models"]


def validate_model(key: str, config: dict) -> None:
    """Validate a model registry entry.

    Raises ValueError with a descriptive message on validation failure.
    """
    for field in REQUIRED_FIELDS:
        if field not in config:
            raise ValueError(f"Model '{key}': missing required field '{field}'")

    if config["architecture"] not in KNOWN_ARCHITECTURES:
        raise ValueError(
            f"Model '{key}': unknown architecture '{config['architecture']}'. "
            f"Known: {', '.join(sorted(KNOWN_ARCHITECTURES))}"
        )

    if config["max_seq_len"] < config["max_input_len"]:
        raise ValueError(
            f"Model '{key}': max_seq_len ({config['max_seq_len']}) must be "
            f">= max_input_len ({config['max_input_len']})"
        )

    if not (0 < config["expected_vram_gb"] <= 32):
        raise ValueError(
            f"Model '{key}': expected_vram_gb ({config['expected_vram_gb']}) "
            f"must be between 1 and 32"
        )

    if not config["capabilities"]:
        raise ValueError(f"Model '{key}': capabilities must be non-empty")

    # Validate quant field
    if config["quant"] not in VALID_QUANT_VALUES:
        raise ValueError(
            f"Model '{key}': invalid quant value '{config['quant']}'. "
            f"Must be one of: {', '.join(sorted(VALID_QUANT_VALUES))}"
        )

    # Validate optional quantize_args (must be string if present)
    if "quantize_args" in config and not isinstance(config["quantize_args"], str):
        raise ValueError(
            f"Model '{key}': quantize_args must be a string, "
            f"got {type(config['quantize_args']).__name__}"
        )

    # Validate optional calib_size (must be positive integer if present)
    if "calib_size" in config:
        if not isinstance(config["calib_size"], int) or config["calib_size"] <= 0:
            raise ValueError(
                f"Model '{key}': calib_size must be a positive integer, "
                f"got {config['calib_size']}"
            )

    # Validate optional kv_cache_tokens (must be positive integer if present)
    if "kv_cache_tokens" in config:
        if (
            not isinstance(config["kv_cache_tokens"], int)
            or config["kv_cache_tokens"] <= 0
        ):
            raise ValueError(
                f"Model '{key}': kv_cache_tokens must be a positive integer, "
                f"got {config['kv_cache_tokens']}"
            )


def list_models(models: dict[str, dict]) -> None:
    """Print a table of all registered models."""
    header = f"{'KEY':<30} {'ARCH':<8} {'QUANT':<8} {'VRAM':<6} CAPABILITIES"
    print(header)
    print("-" * len(header))
    for key in sorted(models):
        m = models[key]
        caps = ", ".join(m.get("capabilities", []))
        print(
            f"{key:<30} {m.get('architecture', '?'):<8} "
            f"{m.get('quant', '?'):<8} {m.get('expected_vram_gb', '?'):<6} "
            f"{caps}"
        )


def show_model(key: str, config: dict | None) -> None:
    """Print detailed info for a single model variant."""
    if config is None:
        print(
            format_error(f"Model not found: {key}"),
            file=sys.stderr,
        )
        sys.exit(1)

    gated_str = "yes (HF_TOKEN required)" if config["gated"] else "no"
    caps = ", ".join(config["capabilities"])

    print(f"Key:              {key}")
    print(f"HF Repo:          {config['hf_repo']}")
    print(f"Gated:            {gated_str}")
    print(f"Architecture:     {config['architecture']}")
    print(f"Dtype:            {config['dtype']}")
    print(f"Quantization:     {config['quant']}")
    print(f"Max Batch Size:   {config['max_batch_size']}")
    print(f"Max Input Len:    {config['max_input_len']}")
    print(f"Max Seq Len:      {config['max_seq_len']}")
    print(f"Expected VRAM:    {config['expected_vram_gb']} GB")
    print(f"Capabilities:     {caps}")


def main() -> None:
    """CLI entry point for registry commands."""
    if len(sys.argv) < 2:
        print("Usage: registry.py <list|show> [model-key]", file=sys.stderr)
        sys.exit(1)

    command = sys.argv[1]
    models = load_registry()

    if command == "list":
        for key, config in models.items():
            validate_model(key, config)
        list_models(models)
    elif command == "show":
        if len(sys.argv) < 3:
            print(
                format_error("registry show requires a model key"),
                file=sys.stderr,
            )
            sys.exit(1)
        model_key = sys.argv[2]
        config = models.get(model_key)
        if config is None:
            print(
                format_error(f"Model not found: {model_key}"),
                file=sys.stderr,
            )
            sys.exit(1)
        validate_model(model_key, config)
        show_model(model_key, config)
    else:
        print(
            format_error(f"Unknown command: {command}"),
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
