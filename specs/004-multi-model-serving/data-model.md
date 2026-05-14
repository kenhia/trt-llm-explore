# Data Model: Multi-Model Serving

**Sprint**: 004-multi-model-serving  
**Date**: 2026-05-09

## Entities

### Model Entry (Extended)

**Source**: `models.toml` `[models.<key>]` section  
**Owner**: `registry.py`

Existing fields unchanged. One new optional field added:

| Field | Type | Required | Default | Validation |
|-------|------|----------|---------|------------|
| `kv_cache_tokens` | integer | No | (absent → fraction-based) | Must be positive integer (>0) when present |

**Behavior**:
- When `kv_cache_tokens` is present: setup emits `max_tokens_in_paged_kv_cache`
  and clears `kv_cache_free_gpu_mem_fraction`
- When absent: existing fraction-based behavior (0.80 vision, 0.90 standard)

**Example**:
```toml
[models.llama-3_1-8b-fp8]
hf_repo = "meta-llama/Meta-Llama-3.1-8B-Instruct"
gated = true
architecture = "llama"
dtype = "float16"
quant = "fp8"
calib_size = 512
max_batch_size = 4
max_input_len = 2048
max_seq_len = 4096
expected_vram_gb = 9
capabilities = ["chat"]
kv_cache_tokens = 2048
```

### Variable Map (Modified)

**Source**: `setup_repo.py` `build_variable_map()` return value  
**Consumer**: config.pbtxt template substitution

Two existing entries change behavior based on `kv_cache_tokens`:

| Variable | Without `kv_cache_tokens` | With `kv_cache_tokens` |
|----------|--------------------------|----------------------|
| `${max_tokens_in_paged_kv_cache}` | `""` (empty) | `str(kv_cache_tokens)` |
| `${kv_cache_free_gpu_mem_fraction}` | `"0.80"` or `"0.90"` | `""` (empty) |

### Eval Result JSON (Extended)

**Source**: `eval_latency.py`, `eval_throughput.py`, `eval_vision.py`  
**Storage**: `results/<model-key>/<timestamp>.json`

New field added to top-level result dict:

| Field | Type | Description |
|-------|------|-------------|
| `co_resident_models` | `list[str]` | Model keys loaded in Triton (excluding eval target) at time of evaluation. Empty list if target is the only loaded model. |

**Example**:
```json
{
  "model_key": "llama-3_1-8b-fp8",
  "eval_type": "latency",
  "timestamp": "2026-05-09T12:00:00+00:00",
  "co_resident_models": ["qwen2_5-coder-7b-fp8"],
  "suite": { ... },
  "vram": { ... },
  "prompt_results": [ ... ],
  "aggregate": { ... }
}
```

### Model Lifecycle State

**Source**: computed from filesystem + Triton API  
**Consumer**: `registry-status` command output

| State | Type | Detection |
|-------|------|-----------|
| Built | bool | `$TRTLLM_HOME/engines/<model_key>/` exists with files |
| Setup | bool | `$TRTLLM_HOME/model_repo/tensorrt_llm_<model_key>/` exists |
| Loaded | bool / "N/A" | Triton repository index shows READY state |
| Responsive | bool / "N/A" | Inference request succeeds (or N/A if not loaded) |

## Relationships

```text
models.toml (kv_cache_tokens)
    │
    ├──► registry.py: validate_model() validates kv_cache_tokens
    │
    ├──► setup_repo.py: build_variable_map() reads kv_cache_tokens
    │        │
    │        └──► config.pbtxt: max_tokens_in_paged_kv_cache populated
    │
    ├──► triton_client.py: get_loaded_models() queries Triton
    │        │
    │        ├──► registry-status: shows lifecycle state table
    │        │
    │        └──► eval_*.py: populates co_resident_models in results
    │
    └──► eval result JSON: co_resident_models field added
```

## State Transitions

No new state machines. The model lifecycle (registered → built → setup → loaded
→ responsive) already exists implicitly. The `registry-status` command merely
makes it visible — it does not manage state transitions.

## Validation Rules

1. `kv_cache_tokens` must be a positive integer when present (`> 0`)
2. `kv_cache_tokens = 0` is invalid (rejected at validation time)
3. `kv_cache_tokens` is independent of other fields — no cross-field validation
4. Models without `kv_cache_tokens` use fraction-based allocation (backward compatible)
