# Environment Setup

## Hardware Requirements

- **GPU**: NVIDIA RTX 5090 (32 GB VRAM)
- **Driver**: 595.58.03 or later
- **OS**: Ubuntu 24.04

## Software Prerequisites

### Docker + NVIDIA Container Toolkit

Docker must be installed with the NVIDIA Container Toolkit for GPU access:

```bash
# Verify GPU access in Docker
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi
```

### just (task runner)

```bash
# Install just
curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh | bash -s -- --to /usr/local/bin
```

### uv (Python package manager)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Environment Variables

Set these in your shell profile (e.g., `~/.bashrc`, `~/.config/fish/config.fish`):

```bash
# Required: shared data directory for engines, weights, and model_repo
export TRTLLM_HOME=/ai/trtllm-explore

# Required for gated models (e.g., Llama)
export HF_TOKEN=hf_your_token_here
```

## Initial Setup

```bash
cd trt-llm-explore

# Install Python dependencies
uv sync

# Pull the Triton container image
docker pull nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3

# Verify the registry loads
just registry-list
```

Alternatively, create a `.env` file at the repo root (loaded by `just` via `set dotenv-load`):

```bash
TRTLLM_HOME=/ai/trtllm-explore
HF_TOKEN=hf_your_token_here
```

## Directory Structure

The `$TRTLLM_HOME` directory contains all TRT-LLM artifacts:

```
$TRTLLM_HOME/
├── models/          # Downloaded HuggingFace weights
├── engines/         # Built TRT-LLM engines
│   └── <model-key>/
│       ├── rank0.engine
│       ├── config.json
│       └── build_metadata.json
├── model_repo/      # Triton pipeline directories
└── cache/           # HuggingFace cache
```
