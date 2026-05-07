# Usage Guide

## Adding a New Model

1. Add an entry to `models.toml`:

```toml
[models.your-model-key]
hf_repo = "org/model-name"
gated = false
architecture = "llama"    # or "qwen"
dtype = "float16"
quant = "none"
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 16
capabilities = ["chat"]
```

2. Verify the entry:

```bash
just registry-show your-model-key
```

## Building an Engine

Engine builds run inside the Triton container and require the full GPU.

```bash
# Stop Triton if running
just down

# Build (downloads weights if needed)
just build your-model-key
```

The engine is produced at `$TRTLLM_HOME/engines/<model-key>/` with:
- `rank0.engine` — the compiled engine
- `config.json` — TRT-LLM engine config
- `build_metadata.json` — build provenance

## Setting Up Model Repository

Creates the five Triton pipeline directories with all template variables resolved:

```bash
just setup your-model-key
```

This is idempotent — safe to re-run. Validates that zero `${...}` tokens remain.

## Serving

```bash
# Start Triton
just up

# Wait for healthy
just healthy

# Load a model (5-component pipeline, dependency order)
just load your-model-key

# Unload when done
just unload your-model-key

# Stop Triton
just down
```

## Interactive Chat

```bash
just chat your-model-key
```

Chat commands:
- `/exit` — end session
- `/clear` — reset conversation history
- `/model` — show loaded model

Multi-line input: end a line with `\` to continue on the next line.

If the model is not loaded, `just chat` will auto-load it.

## Latency Evaluation

```bash
just eval-latency your-model-key
```

Results are written to `results/<model-key>/<timestamp>.json` with:

- Per-prompt timing (response time, token count, tokens/second)
- Aggregate statistics (mean, p50, p95, p99)
- VRAM usage snapshot
- Suite metadata for traceability

### Prompt Suites

Prompt suites live in `prompts/` with the naming convention `<capability>.<version>.json`:

```json
{
  "name": "chat-general",
  "version": "001",
  "capability": "chat",
  "warmup_count": 3,
  "prompts": [
    "Explain recursion in simple terms.",
    "What are the laws of thermodynamics?"
  ]
}
```

- **warmup_count**: First N prompts are executed but excluded from aggregate stats (default: 2)
- **capability**: Tags the suite as `chat` or `code`

Run with a specific suite:

```bash
just eval-latency your-model-key chat.001
```

Or by path:

```bash
just eval-latency your-model-key --suite prompts/custom.001.json
```

## Quantization Builds

Models can be built with FP8 or INT4 AWQ quantization. The registry entry controls the build path:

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
capabilities = ["chat", "code"]
```

When `quant != "none"`, the build pipeline uses `quantize.py` (with calibration)
instead of `convert_checkpoint.py`. Optional fields:

- `quantize_args` — extra flags for quantize.py (e.g., `"--awq_block_size 128"`)
- `calib_size` — override calibration sample count (default: 512 for FP8, 32 for AWQ)

## Comparison Reports

Compare eval results across model variants:

```bash
just compare llama-3_1-8b-fp16 llama-3_1-8b-fp8 llama-3_1-8b-awq
```

Generates a Markdown report in `results/comparisons/` with:

- Side-by-side latency metrics (mean, p50, p95, p99)
- Throughput comparison (tokens/second)
- VRAM usage comparison
- Per-metric winner recommendations

The first model key is treated as the baseline for percentage deltas.

## VRAM Monitoring

```bash
just vram
```

Shows current GPU memory usage.
