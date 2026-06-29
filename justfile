# TRT-LLM Exploration Harness
# All user-facing operations are exposed as recipes here.

set dotenv-load := true

# List available recipes
default:
    @just --list

# TRTLLM_HOME must be set (via the environment or .env) — no personal default is assumed
trtllm_home := env("TRTLLM_HOME")
image := "nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3"

# --- Serving ---

# Start the Triton serving container
up:
    docker compose up -d

# Stop the Triton serving container
down:
    docker compose down

# Start Triton + OpenAI-compatible proxy
up-openai:
    docker compose --profile openai up -d --build openai-proxy

# Stop Triton + OpenAI-compatible proxy
down-openai:
    docker compose --profile openai down

# Wait for Triton to be healthy (up to 60s)
healthy:
    #!/usr/bin/env bash
    echo "Waiting for Triton to be healthy..."
    for i in $(seq 1 60); do
      if curl -sf http://localhost:8000/v2/health/ready > /dev/null 2>&1; then
        echo "Triton is ready (${i}s)"
        exit 0
      fi
      sleep 1
    done
    echo "ERROR: Triton not healthy after 60s"
    docker compose logs --tail=20
    exit 1

# --- Registry ---

# List all registered model variants
registry-list:
    uv run python -m src.registry list

# Show details for a specific model variant
registry-show model_key:
    uv run python -m src.registry show {{model_key}}

# Show lifecycle status of all models (built/setup/loaded/responsive)
registry-status:
    uv run python -m src.triton_client registry-status

# --- Build ---

# Build a TRT-LLM engine for a model variant
build model_key:
    uv run python -m src.build {{model_key}}

# --- Setup ---

# Setup Triton model_repo for a built engine
setup model_key:
    uv run python -m src.setup_repo {{model_key}}

# Setup all registered models
setup-all:
    #!/usr/bin/env bash
    set -euo pipefail
    for key in $(uv run python -c "from src.registry import load_registry; print('\n'.join(sorted(load_registry())))"); do
      echo "==> Setting up $key"
      just setup "$key"
    done

# --- Model Load/Unload ---

# Load a model into Triton (5-component pipeline)
load model_key:
    uv run python -m src.triton_client load {{model_key}}

# Unload a model from Triton
unload model_key:
    uv run python -m src.triton_client unload {{model_key}}

# Restart the Triton backend (reclaims VRAM held by the TRT-LLM allocator pool)
restart:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "==> Restarting Triton (drops all loaded models)..."
    docker compose restart triton
    just healthy

# Reliably swap to a model on a single GPU (restart to reclaim VRAM, then load)
swap model_key:
    #!/usr/bin/env bash
    # Use this instead of unload+load: TRT-LLM's cudaMallocAsync pool does not
    # return freed VRAM to the OS on unload, so unload->load can CUDA-OOM (WI #91).
    set -euo pipefail
    just restart
    echo "==> Loading {{model_key}}..."
    just load {{model_key}}

# --- Chat ---

# Start interactive chat session
chat model_key:
    uv run python -m src.chat {{model_key}}

# --- Eval ---

# Run latency evaluation (optional suite: just eval-latency llama-3_1-8b-fp16 chat.001)
eval-latency model_key suite="":
    uv run python -m src.eval_latency {{model_key}} {{ if suite != "" { "--suite " + suite } else { "" } }}

# Generate comparison report between model variants
compare +model_keys:
    uv run python -m src.eval_compare {{model_keys}}

# Run throughput evaluation at concurrency levels 1, 2, 4
eval-throughput model_key suite="":
    uv run python -m src.eval_throughput {{model_key}} {{ if suite != "" { "--suite " + suite } else { "" } }}

# Run vision model evaluation with image+prompt pairs
eval-vision model_key suite="":
    uv run python -m src.eval_vision {{model_key}} {{ if suite != "" { "--suite " + suite } else { "" } }}

# Check GPU VRAM usage
vram:
    @nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | awk -F',' '{printf "Used: %s MiB / %s MiB (%.1f%%)\n", $1, $2, ($1/$2)*100}'

# --- Dev ---

# Format code
fmt:
    uv run ruff format .

# Lint code
lint:
    uv run ruff check --fix .

# Run tests
test:
    uv run pytest

# Full pre-commit check
check: fmt lint test
