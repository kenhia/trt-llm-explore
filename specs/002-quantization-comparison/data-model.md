# Data Model: Quantization & Comparison

**Feature**: 002-quantization-comparison  
**Date**: 2026-05-06

## Entities

### Model Registry Entry (extended)

Extends the existing `models.toml` entry with quantization-specific fields.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `hf_repo` | string | yes | HuggingFace model repository |
| `gated` | bool | yes | Requires HF_TOKEN for download |
| `architecture` | string | yes | Architecture key (llama, qwen) |
| `dtype` | string | yes | Base dtype (float16) |
| `quant` | string | yes | Quantization: none, fp8, int4_awq |
| `quantize_args` | string | no | Extra args for quantize.py |
| `calib_size` | int | no | Override calibration sample count |
| `max_batch_size` | int | yes | Max batch size for engine build |
| `max_input_len` | int | yes | Max input sequence length |
| `max_seq_len` | int | yes | Max total sequence length |
| `expected_vram_gb` | int | yes | Declared VRAM budget |
| `capabilities` | list[str] | yes | Capability tags: chat, code |

**Validation rules**:
- `quant` must be one of: `"none"`, `"fp8"`, `"int4_awq"`
- If `quant != "none"`, the build pipeline uses `quantize.py` instead of
  `convert_checkpoint.py`
- `calib_size` defaults to 512 for FP8, 32 for INT4 AWQ if not specified
- `quantize_args` are appended as extra flags to the `quantize.py` invocation

### Prompt Suite

Versioned collection of prompts stored as JSON in `prompts/`.

```json
{
  "name": "chat-general",
  "version": "001",
  "capability": "chat",
  "warmup_count": 3,
  "prompts": [
    "Explain the concept of recursion in simple terms.",
    "What are the three laws of thermodynamics?",
    ...
  ]
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | yes | Human-readable suite identifier |
| `version` | string | yes | Suite version (for result traceability) |
| `capability` | string | yes | Capability tag: chat, code |
| `warmup_count` | int | no | Prompts to discard from stats (default: 2) |
| `prompts` | list[str] | yes | Ordered list of evaluation prompts |

**Naming convention**: `<capability>.<version>.json` (e.g., `chat.001.json`)

### Eval Result

Per-model timestamped JSON stored in `results/<model-key>/`.

```json
{
  "model_key": "llama-3_1-8b-fp8",
  "timestamp": "2026-05-06T21:30:00Z",
  "suite": {
    "name": "chat-general",
    "version": "001",
    "capability": "chat",
    "prompt_count": 30
  },
  "vram": {
    "before_load_mb": 450,
    "after_load_mb": 9200,
    "delta_mb": 8750
  },
  "prompt_results": [
    {
      "prompt_index": 0,
      "prompt": "Explain the concept of recursion...",
      "response": "Recursion is a programming technique...",
      "response_time_ms": 1234.5,
      "token_count": 87,
      "is_warmup": false
    }
  ],
  "aggregate": {
    "total_prompts": 30,
    "warmup_discarded": 2,
    "scored_prompts": 28,
    "mean_ms": 1150.2,
    "median_ms": 1120.0,
    "p95_ms": 1580.3,
    "p99_ms": 1820.1,
    "tokens_per_second": 42.5,
    "total_tokens": 2380,
    "total_time_s": 56.0
  }
}
```

| Field | Type | Description |
|-------|------|-------------|
| `model_key` | string | Registry key of evaluated model |
| `timestamp` | string | ISO 8601 UTC timestamp |
| `suite` | object | Prompt suite metadata |
| `vram` | object | VRAM measurement (before/after/delta in MB) |
| `prompt_results` | list | Per-prompt response data |
| `aggregate` | object | Statistical summary (excluding warmup) |

### Comparison Report

Generated Markdown stored in `results/comparisons/`.

| Section | Content |
|---------|---------|
| Header | Models compared, date, suite used |
| Summary table | Side-by-side metrics with % differences |
| VRAM comparison | Memory usage per variant |
| Latency distribution | p50/p95/p99 per variant |
| Recommendation | Which variant wins on which dimension |

## State Transitions

### Build Pipeline (extended)

```
Registry Entry
    │
    ├─ quant == "none" ──→ download → convert_checkpoint.py → trtllm-build → Engine
    │
    └─ quant != "none" ──→ download → quantize.py (with calibration) → trtllm-build → Engine
```

### Evaluation Flow

```
Model loaded → Measure VRAM → Run warmup prompts → Run scored prompts → Calculate stats → Write JSON
```

### Comparison Flow

```
Select result files → Load JSON → Align by suite/prompts → Calculate deltas → Generate Markdown
```

## Relationships

```
Model Registry Entry  1 ──→ N  Eval Results (one per run)
Prompt Suite          1 ──→ N  Eval Results (suite used in run)
Eval Result           N ──→ 1  Comparison Report (multiple results compared)
```
