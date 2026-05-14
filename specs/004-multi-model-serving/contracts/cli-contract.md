# CLI Contract: Multi-Model Serving

**Sprint**: 004-multi-model-serving  
**Date**: 2026-05-09

## Modified Commands

### `just setup <model-key>`

No CLI signature change. Behavior changes based on `kv_cache_tokens` in models.toml.

**With `kv_cache_tokens`**:
```
$ just setup llama-3_1-8b-fp8
Extracting templates from Triton container...
Generating pipeline: tensorrt_llm_llama-3_1-8b-fp8
  KV cache: 2048 tokens (absolute)
Generating pipeline: preprocessing_llama-3_1-8b-fp8
...
Setup complete for llama-3_1-8b-fp8
```

**Without `kv_cache_tokens`** (unchanged behavior):
```
$ just setup llama-3_1-8b-fp16
Extracting templates from Triton container...
Generating pipeline: tensorrt_llm_llama-3_1-8b-fp16
  KV cache: 90% free GPU memory (fraction)
...
Setup complete for llama-3_1-8b-fp16
```

**Validation error**:
```
$ just setup bad-model  # where kv_cache_tokens = 0
ERROR: Model 'bad-model': kv_cache_tokens must be a positive integer, got 0
```

### `just load <model-key>` / `just unload <model-key>`

No signature or behavioral changes. These already work per-model via Triton
model control API. Multiple models can be loaded sequentially:

```
$ just load llama-3_1-8b-fp8
Loading tensorrt_llm_llama-3_1-8b-fp8...
  tensorrt_llm_llama-3_1-8b-fp8 ready
...
Model llama-3_1-8b-fp8 loaded successfully

$ just load qwen2_5-coder-7b-fp8
Loading tensorrt_llm_qwen2_5-coder-7b-fp8...
  tensorrt_llm_qwen2_5-coder-7b-fp8 ready
...
Model qwen2_5-coder-7b-fp8 loaded successfully
```

Unloading one model does not affect the other:
```
$ just unload llama-3_1-8b-fp8
Unloading ensemble_llama-3_1-8b-fp8...
...
Model llama-3_1-8b-fp8 unloaded
# qwen2_5-coder-7b-fp8 remains loaded
```

## New Commands

### `just registry-status`

Shows lifecycle state of all registered models in a table.

**Recipe**:
```just
registry-status:
    uv run python -m src.triton_client registry-status
```

**Output (Triton running)**:
```
MODEL                          BUILT  SETUP  LOADED  RESPONSIVE
llama-3_1-8b-fp16              yes    yes    yes     yes
llama-3_1-8b-fp8               yes    yes    no      -
llama-3_1-8b-awq               yes    no     no      -
qwen2_5-coder-7b-fp16          yes    yes    yes     yes
mistral-7b-fp16                no     no     no      -
phi-3_5-mini-fp16              no     no     no      -
qwen2_5-coder-7b-fp8           yes    yes    no      -
llava-1_5-7b-fp16              yes    yes    no      -
qwen2-vl-7b-fp16               yes    yes    no      -
```

**Output (Triton not running)**:
```
MODEL                          BUILT  SETUP  LOADED  RESPONSIVE
llama-3_1-8b-fp16              yes    yes    N/A     N/A
llama-3_1-8b-fp8               yes    yes    N/A     N/A
...
(Triton server is not running — loaded/responsive states unavailable)
```

**Columns**:
- **MODEL**: Model key from registry
- **BUILT**: `yes`/`no` — engine directory exists with files
- **SETUP**: `yes`/`no` — model_repo pipeline directory exists
- **LOADED**: `yes`/`no`/`N/A` — Triton reports model as READY
- **RESPONSIVE**: `yes`/`no`/`-`/`N/A` — model responds to inference

`-` means "not applicable" (not loaded, so responsiveness is irrelevant).  
`N/A` means Triton is unavailable.

### Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Error (validation failure, Triton error, etc.) |

## Modified Output: Eval Result JSON

All eval commands (`eval-latency`, `eval-throughput`, `eval-vision`) add a
`co_resident_models` field to the result JSON:

```json
{
  "model_key": "llama-3_1-8b-fp8",
  "eval_type": "latency",
  "co_resident_models": ["qwen2_5-coder-7b-fp8"],
  ...
}
```

When only one model is loaded, the field is an empty list:
```json
{
  "model_key": "llama-3_1-8b-fp8",
  "eval_type": "latency",
  "co_resident_models": [],
  ...
}
```

When Triton is unreachable for the co-resident query (shouldn't happen during
eval since eval requires Triton), the field is omitted.
