# trt-llm-explore

TRT-LLM Model Exploration Harness for NVIDIA RTX 5090 (32 GB VRAM).

A config-driven CLI harness for building, serving, chatting with, and evaluating
TRT-LLM models via Triton Inference Server. Supports multiple architectures
(Llama, Qwen, Phi, Mistral), throughput testing, VRAM profiling, and vision
models. All operations are driven by a TOML model registry and exposed as
`just` recipes.

## Prerequisites

- NVIDIA RTX 5090 with driver 595.58.03+
- Docker with NVIDIA Container Toolkit (`nvidia-ctk`)
- [`just`](https://just.systems/) task runner
- [`uv`](https://docs.astral.sh/uv/) Python package manager
- `$TRTLLM_HOME` environment variable set (e.g., `/ai/trtllm-explore`)
- `HF_TOKEN` environment variable set (for gated models like Llama)
- Triton container image: `nvcr.io/nvidia/tritonserver:25.05-trtllm-python-py3`

## Quickstart

```bash
# Install Python dependencies
uv sync

# List registered models
just registry-list

# Build an engine (stop serving first)
just down
just build llama-3_1-8b-fp16

# Setup Triton model repository
just setup llama-3_1-8b-fp16

# Start Triton + the OpenAI proxy, then load the model
just up
just up-openai      # OpenAI-compatible API on :8003 (needed by the LangChain client)
just healthy
just load llama-3_1-8b-fp16

# Interactive chat
just chat llama-3_1-8b-fp16

# Run latency evaluation
just eval-latency llama-3_1-8b-fp16

# Cleanup
just unload llama-3_1-8b-fp16
just down
```

## Use from LangChain

This harness implements the backend contract consumed by
[**trt-llm-langchain**](https://github.com/kenhia/trt-llm-langchain) (`ChatTrtLlm`): an
OpenAI-compatible proxy (`just up-openai`, port 8003) plus the Triton KServe v2 control plane
(port 8000). After `just up && just up-openai && just load <key>`, point `ChatTrtLlm` at this
server. See the client's
[backend contract](https://github.com/kenhia/trt-llm-langchain/blob/main/docs/03-backend-contract.md).

## Available Commands

| Command | Description |
|---------|-------------|
| `just registry-list` | List all registered model variants |
| `just registry-show <key>` | Show details for a model variant |
| `just build <key>` | Build a TRT-LLM engine |
| `just setup <key>` | Setup Triton model_repo directories |
| `just up` | Start Triton serving container |
| `just up-openai` | Start the OpenAI-compatible proxy (port 8003) |
| `just healthy` | Wait for Triton to be healthy (up to 60s) |
| `just down` | Stop Triton serving container |
| `just load <key>` | Load model into Triton |
| `just unload <key>` | Unload model from Triton |
| `just restart` | Restart Triton (reclaims VRAM held by the TRT-LLM pool) |
| `just swap <key>` | Reliable single-GPU swap: restart, then load `<key>` |
| `just chat <key>` | Start interactive chat |
| `just eval-latency <key> [suite]` | Run latency evaluation |
| `just eval-throughput <key> [suite]` | Run throughput evaluation (concurrency 1/2/4) |
| `just eval-vision <key> [suite]` | Run vision model evaluation |
| `just compare <key1> <key2> [...]` | Generate comparison report |
| `just vram` | Check GPU VRAM usage |

## Development

```bash
# Format code
just fmt

# Lint
just lint

# Run tests
just test

# Full pre-commit check (format + lint + test)
just check
```

See [docs/setup.md](docs/setup.md) for environment setup and
[docs/usage.md](docs/usage.md) for detailed usage instructions.

## Supported Architectures

| Architecture | Models | Converter |
|-------------|--------|-----------|
| `llama` | Llama 3.1, Mistral 7B, LLaVA 1.5 | `llama/convert_checkpoint.py` |
| `qwen` | Qwen2.5 Coder, Qwen2-VL | `qwen/convert_checkpoint.py` |
| `phi` | Phi-3.5 mini | `phi/convert_checkpoint.py` |

Vision models (LLaVA 1.5, Qwen2-VL) use a two-stage build with an additional
vision encoder step. See [docs/usage.md](docs/usage.md) for details.

## Quantization Support

Models can be built with different quantization formats for VRAM/latency tradeoffs:

- **none** — Full FP16 weights (baseline)
- **fp8** — FP8 quantization with calibration (512 samples)
- **int4_awq** — INT4 AWQ with calibration (32 samples)

Set `quant` in `models.toml` and build as normal. See [docs/usage.md](docs/usage.md)
for registry examples and comparison workflow.

## Project Structure

```
src/
├── registry.py          # TOML registry loader, validator, CLI
├── build.py             # Engine build orchestration (Docker, vision two-stage)
├── setup_repo.py        # Model repo template setup + validation
├── chat.py              # Interactive CLI chat (KServe v2 generate)
├── eval_latency.py      # Latency measurement with VRAM profiling
├── eval_throughput.py   # Throughput testing at concurrency levels 1/2/4
├── eval_vision.py       # Vision model evaluation (image+prompt pairs)
├── eval_compare.py      # Comparison report generation (latency, throughput, VRAM)
├── triton_client.py     # KServe v2 model load/unload
└── common.py            # Shared utilities (CONVERTER_PATHS, percentiles, VRAM)

tests/
├── unit/                # Unit tests (run with uv run pytest)
└── integration/         # Integration tests (require Triton)

models.toml              # Model registry
prompts/                 # Versioned evaluation prompt suites
results/                 # Evaluation results (JSON)
results/comparisons/     # Generated comparison reports (Markdown)
```

## License

[MIT](LICENSE) © Ken Hiatt
