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

### Custom Prompt Suites

Create a versioned prompt file in `prompts/`:

```json
{
  "version": "001",
  "description": "My custom prompts",
  "prompts": [
    "First prompt",
    "Second prompt"
  ]
}
```

Run with a custom suite:

```bash
uv run python -m src.eval_latency your-model-key --prompts prompts/custom.001.json
```
