# Data Model: Model Breadth

**Date**: 2026-05-08  
**Feature**: [spec.md](spec.md)

---

## Entities

### ModelEntry (extended)

The existing model registry entity in `models.toml`. Sprint 3 adds new
architecture values and new model entries but does not change the schema.

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `hf_repo` | string | yes | HuggingFace model ID |
| `gated` | bool | yes | Requires HF_TOKEN for download |
| `architecture` | string | yes | Converter selector. Values: `llama`, `qwen`, `phi` |
| `dtype` | string | yes | Build precision. Values: `float16` |
| `quant` | string | yes | Quantization format. Values: `none`, `fp8`, `int4_awq` |
| `quantize_args` | string | no | Extra args for quantize.py |
| `calib_size` | int | no | Calibration dataset size (when quant != none) |
| `max_batch_size` | int | yes | TRT-LLM max batch size |
| `max_input_len` | int | yes | Max input token length |
| `max_seq_len` | int | yes | Max total sequence length |
| `expected_vram_gb` | int | yes | VRAM budget estimate |
| `capabilities` | list[str] | yes | Tags: `chat`, `code`, `vision` |

**New entries** (sprint 3):

| Model Key | Architecture | HF Repo | VRAM (FP16) |
|-----------|-------------|---------|-------------|
| `mistral-7b-fp16` | llama | `mistralai/Mistral-7B-Instruct-v0.3` | ~14 GB |
| `phi-3_5-mini-fp16` | phi | `microsoft/Phi-3.5-mini-instruct` | ~8 GB |
| `qwen2_5-coder-7b-fp8` | qwen | `Qwen/Qwen2.5-Coder-7B-Instruct` | ~5 GB |

**Validation rules**: Same as existing — all required fields must be present,
`architecture` must be in `CONVERTER_PATHS`, `quant` must be in `VALID_QUANT_VALUES`.

---

### ConverterMapping (extended)

The `CONVERTER_PATHS` dict in `common.py`. Maps architecture strings to
converter script paths inside the Triton container.

| Architecture | Converter Path |
|--------------|---------------|
| `llama` | `/app/examples/llama/convert_checkpoint.py` (existing) |
| `qwen` | `/app/examples/qwen/convert_checkpoint.py` (existing) |
| `phi` | `/app/examples/phi/convert_checkpoint.py` (new) |

---

### ThroughputResult (new)

Per-concurrency-level measurement produced by `eval_throughput.py`.

| Field | Type | Description |
|-------|------|-------------|
| `concurrency` | int | Number of simultaneous requests |
| `total_requests` | int | Total requests sent |
| `wall_time_s` | float | Wall-clock duration |
| `requests_per_second` | float | total_requests / wall_time_s |
| `tokens_per_second` | float | total completion tokens / wall_time_s |
| `latency_mean_ms` | float | Mean per-request latency |
| `latency_p50_ms` | float | Median latency |
| `latency_p95_ms` | float | 95th percentile latency |
| `latency_p99_ms` | float | 99th percentile latency |
| `error_count` | int | Non-200 responses |

**Container**: A full throughput eval result file wraps multiple concurrency levels:

```json
{
  "model_key": "llama-3_1-8b-fp16",
  "eval_type": "throughput",
  "timestamp": "2026-05-08T12:00:00Z",
  "suite": "chat.001",
  "build_metadata": { ... },
  "concurrency_levels": [
    { "concurrency": 1, "total_requests": 10, "wall_time_s": 45.2, ... },
    { "concurrency": 2, "total_requests": 10, "wall_time_s": 30.1, ... },
    { "concurrency": 4, "total_requests": 10, "wall_time_s": 22.5, ... }
  ],
  "vram_profile": { ... }
}
```

---

### VRAMProfile (new)

Three-point memory measurement captured during any eval run.

| Field | Type | Description |
|-------|------|-------------|
| `vram_baseline_mb` | int\|null | GPU memory used before model load |
| `vram_loaded_mb` | int\|null | GPU memory after model load, before inference |
| `vram_peak_mb` | int\|null | GPU memory during/after inference |
| `vram_total_mb` | int\|null | Total GPU memory available |

**Null handling**: Fields are null when nvidia-smi is unavailable. The eval
run continues without VRAM data.

**Measurement method**: `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits`
from the host (sees container GPU usage correctly).

---

### EvalResult (extended)

Existing eval result JSON files gain optional `vram_profile` and `eval_type` fields.

| Field | Type | Notes |
|-------|------|-------|
| `model_key` | string | Existing |
| `eval_type` | string | New. Values: `latency`, `throughput` |
| `timestamp` | string | Existing (ISO 8601) |
| `suite` | string | Existing |
| `build_metadata` | object | Existing |
| `prompts` | list | Existing (latency eval) |
| `aggregate` | object | Existing (latency eval) |
| `concurrency_levels` | list | New (throughput eval only) |
| `vram_profile` | VRAMProfile | New (both eval types) |

---

## Relationships

```
ModelEntry (models.toml)
  └─→ ConverterMapping (common.py)     # architecture → converter path
  └─→ EvalResult (results/<key>/*.json)
        ├─→ VRAMProfile                 # embedded in each result
        └─→ ThroughputResult[]          # embedded when eval_type=throughput
```

## State Transitions

No state machines. Models are stateless registry entries.
Eval results are immutable after creation.
