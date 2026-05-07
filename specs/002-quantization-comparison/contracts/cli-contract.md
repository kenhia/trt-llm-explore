# CLI Contract: Quantization & Comparison

**Feature**: 002-quantization-comparison  
**Date**: 2026-05-06

## New/Modified Recipes

### `just build <model-key>` (modified)

Extends existing build recipe to handle quantized models.

**Behavior change**: When registry entry has `quant != "none"`, the build
pipeline calls `quantize.py` instead of `convert_checkpoint.py`.

```bash
# FP8 build (new)
just build llama-3_1-8b-fp8

# INT4 AWQ build (new)
just build llama-3_1-8b-awq

# FP16 build (unchanged behavior)
just build llama-3_1-8b-fp16
```

**Exit codes**:
- 0: Success
- 1: Error (serving container running, missing weights, quantization failure)

**Output**: Progress messages to stdout, errors to stderr.

---

### `just eval <model-key> [suite]` (modified)

Extends existing eval to support suite selection and enhanced result schema.

```bash
# Run default suite
just eval llama-3_1-8b-fp8

# Run specific suite
just eval llama-3_1-8b-fp8 chat.001

# Run code-specific suite
just eval llama-3_1-8b-fp8 code.001
```

**Arguments**:
- `model-key` (required): Model to evaluate (must be loaded)
- `suite` (optional): Prompt suite filename without `.json` extension.
  Defaults to first available suite matching model's capabilities.

**Exit codes**:
- 0: Success, result file written
- 1: Error (model not loaded, suite not found, server unhealthy)

**Output**:
- Per-prompt progress (prompt index, response time)
- Aggregate summary table on completion
- Path to result JSON file

---

### `just compare <key1> <key2> [key3...]` (new)

Generate a comparison report from eval results.

```bash
# Compare two variants
just compare llama-3_1-8b-fp16 llama-3_1-8b-fp8

# Compare three variants
just compare llama-3_1-8b-fp16 llama-3_1-8b-fp8 llama-3_1-8b-awq
```

**Arguments**:
- Two or more model keys (required). Uses most recent result file for each.

**Exit codes**:
- 0: Success, report written
- 1: Error (missing results, no common suite, fewer than 2 models)

**Output**:
- Summary table to stdout
- Path to generated Markdown report in `results/comparisons/`

---

### `just vram` (new)

Report current GPU VRAM usage.

```bash
just vram
# Output: Used: 9200 MB / 32768 MB (28.1%)
```

**Exit codes**:
- 0: Success
- 1: Error (nvidia-smi unavailable)

---

## Registry Schema Extensions

New model entries in `models.toml`:

```toml
[models.llama-3_1-8b-fp8]
hf_repo = "meta-llama/Meta-Llama-3.1-8B-Instruct"
gated = true
architecture = "llama"
dtype = "float16"
quant = "fp8"
quantize_args = "--kv_cache_dtype fp8"
calib_size = 512
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 9
capabilities = ["chat"]

[models.llama-3_1-8b-awq]
hf_repo = "meta-llama/Meta-Llama-3.1-8B-Instruct"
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
capabilities = ["chat"]
```

## Prompt Suite File Format

```json
{
  "name": "chat-general",
  "version": "001",
  "capability": "chat",
  "warmup_count": 3,
  "prompts": ["...", "..."]
}
```

**Location**: `prompts/<capability>.<version>.json`

## Result File Schema

See [data-model.md](../data-model.md) for full Eval Result schema.

**Location**: `results/<model-key>/<timestamp>.json`

## Comparison Report Location

**Location**: `results/comparisons/<timestamp>.md`
