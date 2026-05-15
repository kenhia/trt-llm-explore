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

## Decoupled Mode

As of sprint 005, `decoupled_mode = true` is the default in setup_repo.py.
This enables Triton's `generate_stream` SSE endpoint, which is required for
the OpenAI proxy's streaming support. After updating to sprint 005, re-run
setup for all models:

```bash
just setup-all
```

No engine rebuild is needed — this only updates the Triton model repository
configuration files.

## Model Registry Examples

### Standard (no quantization)

```toml
[models.llama-3_1-8b-fp16]
hf_repo = "meta-llama/Llama-3.1-8B-Instruct"
gated = true
architecture = "llama"
dtype = "float16"
quant = "none"
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 16
kv_cache_tokens = 8192
capabilities = ["chat", "code"]
```

### FP8 Quantization

```toml
[models.llama-3_1-8b-fp8]
hf_repo = "meta-llama/Llama-3.1-8B-Instruct"
gated = true
architecture = "llama"
dtype = "float16"
quant = "fp8"
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 10
kv_cache_tokens = 8192
capabilities = ["chat", "code"]
```

### INT4 AWQ Quantization

```toml
[models.llama-3_1-8b-awq]
hf_repo = "meta-llama/Llama-3.1-8B-Instruct"
gated = true
architecture = "llama"
dtype = "float16"
quant = "int4_awq"
quantize_args = "--awq_block_size 128"
calib_size = 32
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 6
kv_cache_tokens = 8192
capabilities = ["chat", "code"]
```

## Supported Architectures

| Architecture | Converter Path | Notes |
|--------------|---------------|-------|
| `llama` | `/app/examples/llama/convert_checkpoint.py` | Also used for Mistral models |
| `qwen` | `/app/examples/qwen/convert_checkpoint.py` | Qwen2 / Qwen2.5 family |
| `phi` | `/app/examples/phi/convert_checkpoint.py` | Phi-2, Phi-3, Phi-3.5, Phi-4 |

Mistral uses `architecture = "llama"` because TRT-LLM's llama converter
handles Mistral natively (sliding window attention, different rope_theta).

## Vision Model Build Prerequisites

Vision models (e.g., LLaVA) use a two-stage build pipeline:

1. **LLM engine**: Standard convert + trtllm-build (with `--max_multimodal_len`)
2. **Vision encoder**: Built via `build_multimodal_engine.py --model_type <type>`

Vision models use `/app/all_models/multimodal/` Triton templates instead of
`/app/all_models/inflight_batcher_llm/`.

The `capabilities = ["vision"]` and `vision_type` fields in `models.toml`
trigger the two-stage build automatically. Supported vision types:

- `llava` — LLaVA 1.5 (CLIP preprocessor, `max_multimodal_len = 576`)
- `qwen2_vl` — Qwen2-VL (native image preprocessing, `max_multimodal_len = 4096`)
