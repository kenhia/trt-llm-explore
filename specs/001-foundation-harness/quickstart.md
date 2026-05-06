# Quickstart: Foundation Harness

**Feature**: 001-foundation-harness

## Prerequisites

- NVIDIA RTX 5090 with driver 595.58.03+
- Docker with NVIDIA Container Toolkit (`nvidia-ctk`)
- `just` task runner installed
- `uv` Python package manager installed
- `$TRTLLM_HOME` environment variable set (e.g., `/ai/trtllm-poc`)
- `HF_TOKEN` environment variable set (for gated models like Llama)
- Triton container image pulled: `nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3`

## Setup

```bash
# Clone and install Python dependencies
cd trt-llm-explore
uv sync

# Verify registry loads correctly
just registry list
```

## Workflow: Add → Build → Setup → Serve → Chat

### 1. Define a model variant

Edit `models.toml`:

```toml
[models.llama-3.1-8b-fp16]
hf_repo = "meta-llama/Meta-Llama-3.1-8B-Instruct"
gated = true
architecture = "llama"
dtype = "float16"
quant = "none"
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 16
capabilities = ["chat"]
```

### 2. Build the engine

```bash
# Ensure Triton is not running
just down

# Build engine (downloads HF weights if needed)
just build llama-3.1-8b-fp16
```

### 3. Setup Triton model repository

```bash
just setup llama-3.1-8b-fp16
```

### 4. Start Triton and load the model

```bash
just up
just load llama-3.1-8b-fp16
```

### 5. Chat

```bash
just chat
```

Use `/exit` to quit, `/clear` to reset history, `/model` to see which model is loaded.

### 6. Run latency evaluation

```bash
just eval-latency llama-3.1-8b-fp16
# Results written to results/llama-3.1-8b-fp16/<timestamp>.json
```

## Development

```bash
# Run tests
uv run pytest

# Format and lint
uv run ruff format .
uv run ruff check --fix .

# Full pre-commit check
uv run ruff format . && uv run ruff check --fix . && uv run pytest
```
