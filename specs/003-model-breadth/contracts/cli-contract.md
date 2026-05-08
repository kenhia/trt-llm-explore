# CLI Contract: Model Breadth

**Date**: 2026-05-08  
**Feature**: [spec.md](../spec.md)

---

## New / Modified `just` Recipes

### `just eval-throughput <model_key> [suite]`

Run concurrent throughput evaluation against a loaded model.

| Parameter | Required | Default | Description |
|-----------|----------|---------|-------------|
| `model_key` | yes | — | Model key from models.toml |
| `suite` | no | `chat.001` | Prompt suite name (resolved from `prompts/`) |

**Behavior**:
1. Validates model_key exists in registry
2. Sends prompts at concurrency levels 1, 2, 4
3. Records per-level metrics (req/s, latency percentiles, errors)
4. Captures VRAM profile (baseline, loaded, peak)
5. Writes result JSON to `results/<model_key>/<timestamp>.json`

**Output**: JSON file with `eval_type: "throughput"`

**Exit codes**:

| Code | Meaning |
|------|---------|
| 0 | Success (individual request errors are recorded, not fatal) |
| 1 | Model key not found in registry |
| 1 | Cannot connect to Triton server |

**Example**:
```bash
just eval-throughput llama-3_1-8b-fp16
just eval-throughput llama-3_1-8b-fp16 code.001
```

---

### `just eval-latency <model_key> [suite]` (modified)

Existing command. Modified to include VRAM profile in output.

**New output fields** in result JSON:
```json
{
  "eval_type": "latency",
  "vram_profile": {
    "vram_baseline_mb": 850,
    "vram_loaded_mb": 16500,
    "vram_peak_mb": 17200,
    "vram_total_mb": 32768
  }
}
```

**Backward compatibility**: Existing result files without `vram_profile` remain
valid. Comparison reports handle missing VRAM data gracefully.

---

### `just compare +model_keys` (modified)

Existing command. Extended to include throughput and VRAM sections when data
is available.

**New report sections** (appended to existing comparison Markdown):

```markdown
## Throughput Comparison

| Model | Concurrency | Req/s | Latency p50 | Latency p95 | Errors |
|-------|------------|-------|-------------|-------------|--------|
| llama-3_1-8b-fp16 | 1 | 2.1 | 480ms | 520ms | 0 |
| llama-3_1-8b-fp16 | 4 | 3.8 | 1050ms | 1200ms | 0 |

## VRAM Profile

| Model | Baseline | Loaded | Peak | Delta (Load) | Delta (Inference) |
|-------|----------|--------|------|---------------|-------------------|
| llama-3_1-8b-fp16 | 850 MB | 16500 MB | 17200 MB | +15650 MB | +700 MB |
```

**Behavior**: Sections are only included when at least one model has throughput
or VRAM data. Missing data for a model shows `—` in the table.

---

## New Python Module CLI

### `python -m src.eval_throughput <model_key> [--suite <name>]`

Direct Python entry point for throughput evaluation.

| Argument | Type | Required | Default | Description |
|----------|------|----------|---------|-------------|
| `model_key` | positional | yes | — | Model key from registry |
| `--suite` | option | no | `""` | Prompt suite name |

---

## Result JSON Schema Changes

### New: Throughput result

```json
{
  "model_key": "string",
  "eval_type": "throughput",
  "timestamp": "ISO 8601",
  "suite": "string",
  "build_metadata": {
    "image_tag": "string",
    "build_timestamp": "string",
    "quant_format": "string"
  },
  "concurrency_levels": [
    {
      "concurrency": 1,
      "total_requests": 10,
      "wall_time_s": 45.2,
      "requests_per_second": 0.22,
      "tokens_per_second": 55.3,
      "latency_mean_ms": 4520,
      "latency_p50_ms": 4480,
      "latency_p95_ms": 4890,
      "latency_p99_ms": 5100,
      "error_count": 0
    }
  ],
  "vram_profile": {
    "vram_baseline_mb": 850,
    "vram_loaded_mb": 16500,
    "vram_peak_mb": 17200,
    "vram_total_mb": 32768
  }
}
```

### Modified: Latency result (new fields)

```json
{
  "eval_type": "latency",
  "vram_profile": { ... }
}
```

Both `eval_type` and `vram_profile` are optional for backward compatibility
with existing sprint 2 results.
